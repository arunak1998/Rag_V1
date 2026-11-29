"""Evaluate our RAG against the golden test set (golden_set.json), step by step.

1. Extraction  - did clean text come out of the PDFs? (junk headers/footers, broken sentences)
2. Chunking    - right size, under the embedding limit, each fact whole inside one chunk?
3. Retrieval   - is the correct chunk in the top-K? (Recall@K, MRR, context precision)
4. Generation  - is the answer faithful, relevant and correct? (LLM-as-judge)
Then end-to-end: which step caused each failure? (plus the oracle test)

Writes frontend/src/data/eval.json.  Run after ingest.py:  uv run evaluate.py
"""

import json
import os
import re
from datetime import date
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from export_demo_data import short_source
from rag import PROMPT, get_llm, load_vectorstore

GOLDEN_SET = Path("golden_set.json")
OUTPUT = Path("frontend/src/data/eval.json")
K = 4  # chunks sent to the LLM, same as the app
K_MAX = 10  # how deep we look for the correct chunk
EMBEDDING_MAX_TOKENS = 2048  # gemini-embedding-001 input limit

JUDGE_PROMPT = ChatPromptTemplate.from_template(
    """You are grading a RAG system's answer. Be strict and fair.

Question: {question}

Context given to the model:
{context}

Model's answer: {answer}

Reference answer (ground truth): {reference}

Grade three things:
- faithfulness: is every claim in the answer supported by the context? "faithful", "partly" or "unfaithful". An honest "I don't know" is faithful.
- relevancy: does the answer address the question? "relevant", "partly" or "irrelevant". An honest "I don't know" counts as relevant only if the context has no answer.
- correctness: does the answer match the reference answer? "correct", "partly" or "incorrect". Extra correct detail is fine; missing or contradicting the key fact is not.

Reply with JSON only:
{{"faithfulness": "...", "relevancy": "...", "correctness": "...", "reason": "one short sentence"}}"""
)

SCORES = {"faithful": 1, "relevant": 1, "correct": 1, "partly": 0.5}


def normalize(text):
    """Lowercase, straight quotes, single spaces: so evidence matches across line breaks."""
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def contains_evidence(text, evidence):
    return any(normalize(e) in normalize(text) for e in evidence)


def location(metadata):
    return {"source": short_source(metadata), "page": metadata["page"] + 1}


# ---------- Stored chunks ----------

def stored_chunks(vectorstore):
    """Every chunk exactly as it sits in Qdrant: text + metadata."""
    points, _ = vectorstore.client.scroll(vectorstore.collection_name, limit=10_000, with_payload=True)
    return [p.payload for p in points]


# ---------- 1. Retrieval evaluation ----------

def retrieve(vectorstore, question):
    """Top K_MAX chunks with similarity scores, best first."""
    return vectorstore.similarity_search_with_score(question, k=K_MAX)


def hit_rank(results, evidence):
    """1-based rank of the first chunk holding the evidence, or None if not in the top K_MAX."""
    for rank, (doc, _) in enumerate(results, start=1):
        if contains_evidence(doc.page_content, evidence):
            return rank
    return None


def context_precision(results, evidence_pages):
    """Share of the top-K chunks that come from a page holding the evidence."""
    top = [location(doc.metadata) for doc, _ in results[:K]]
    return sum(loc in evidence_pages for loc in top) / K


# ---------- 2. Generation evaluation ----------

def generate_answer(llm, question, context):
    return (PROMPT | llm | StrOutputParser()).invoke({"context": context, "question": question})


def judge(llm, question, context, answer, reference):
    """LLM-as-judge: faithfulness, relevancy and correctness labels plus a reason."""
    raw = (JUDGE_PROMPT | llm | StrOutputParser()).invoke(
        {"question": question, "context": context, "answer": answer, "reference": reference}
    )
    return json.loads(re.search(r"\{.*\}", raw, re.S).group())


# ---------- 3. End-to-end diagnosis ----------

def diagnose(row):
    """Pass/partial/fail, and which suspect is the culprit when it fails."""
    correctness = row["judge"]["correctness"]
    verdict = {"correct": "pass", "partly": "partial"}.get(correctness, "fail")

    if not row["answerable"]:
        if verdict == "pass":
            return verdict, None, "Said it doesn't know. Correct: the documents don't cover this."
        return verdict, "llm", "Should have said it doesn't know, but answered anyway."

    rank = row["hit_rank"]
    in_top_k = rank is not None and rank <= K
    if verdict == "pass":
        note = f"Correct chunk ranked #{rank}." if in_top_k else "Correct, using another chunk with the same fact."
        return verdict, None, note
    if not in_top_k:
        if rank:
            return verdict, "retrieval", f"Correct chunk ranked #{rank}, outside the top {K}: rerank or raise K."
        return verdict, "retrieval", f"Correct chunk not in the top {K_MAX}: check extraction, embedding and chunking."
    problem = "incomplete" if verdict == "partial" else "wrong"
    return verdict, "llm", f"Correct chunk was #{rank} in the context, but the answer is {problem}."


def oracle_test(llm, row, chunks):
    """Give the LLM only the evidence chunk(s). A correct answer means the LLM itself is fine."""
    context = "\n\n".join(c["page_content"] for c in chunks if contains_evidence(c["page_content"], row["evidence"]))
    answer = generate_answer(llm, row["question"], context)
    grade = judge(llm, row["question"], context, answer, row["reference_answer"])
    return {"answer": answer, "correctness": grade["correctness"]}


# ---------- Extraction and chunking checks (no LLM needed) ----------

JUNK_LINE = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2}, \d{1,2}:\d{2} [AP]M .*"  # browser print timestamp header
    r"|https://\S+ \d+/\d+"  # URL + page counter footer
    r"|Feedback|Help Center|Meta AI support assistant|Ask a question\.\.\.)$"  # web page UI text
)
DISPLACED_LINK = re.compile(r"\w  \w| \.(\s|$)")  # "We use  to provide" / "about you ." (link text pulled out)


def strip_junk(text):
    return "\n".join(line for line in text.splitlines() if not JUNK_LINE.match(line.strip()))


def snippet_around(text, pattern, width=90):
    """The text around the first match, for showing an example."""
    match = pattern.search(text)
    return text[max(0, match.start() - width) : match.end() + width].strip()


def extraction_checks(chunks):
    """Did clean text come out of the PDFs?"""
    texts = [c["page_content"] for c in chunks]
    with_junk = [t for t in texts if strip_junk(t) != t]
    junk_only = [t for t in with_junk if len(strip_junk(t).strip()) < 100]
    displaced = [t for t in texts if DISPLACED_LINK.search(t)]

    return {
        "chunks": len(texts),
        "header_footer_chunks": len(with_junk),
        "junk_only_chunks": len(junk_only),
        "junk_example": junk_only[0] if junk_only else None,
        "displaced_link_chunks": len(displaced),
        "displaced_example": snippet_around(displaced[0], DISPLACED_LINK) if displaced else None,
    }


SENTENCE_END = tuple(".!?:;\"”’)")


def chunking_checks(chunks, golden):
    """Are the chunks a good size, and does each fact sit whole inside one chunk?"""
    texts = [c["page_content"] for c in chunks]
    lengths = [len(t) for t in texts]
    content = [strip_junk(t).strip() for t in texts]
    answerable = [g for g in golden if g["evidence"]]
    intact = [g for g in answerable if any(contains_evidence(t, g["evidence"]) for t in texts)]

    return {
        "chunks": len(texts),
        "min_chars": min(lengths),
        "avg_chars": round(sum(lengths) / len(lengths)),
        "max_chars": max(lengths),
        "max_tokens_est": max(lengths) // 4,  # ~4 characters per token
        "embedding_max_tokens": EMBEDDING_MAX_TOKENS,
        "tiny_chunks": sum(len(c) < 200 for c in content),  # under 200 characters of real text
        "mid_sentence_ends": sum(bool(c) and not c.endswith(SENTENCE_END) for c in content),
        "evidence_intact": len(intact),
        "evidence_total": len(answerable),
    }


# ---------- Run ----------

def evaluate_row(vectorstore, llm, chunks, item):
    results = retrieve(vectorstore, item["question"])
    context = "\n\n".join(doc.page_content for doc, _ in results[:K])
    answerable = bool(item["evidence"])
    evidence_pages = [
        location(c["metadata"]) for c in chunks if answerable and contains_evidence(c["page_content"], item["evidence"])
    ]

    row = {
        **item,
        "answerable": answerable,
        "evidence_pages": evidence_pages,
        "hit_rank": hit_rank(results, item["evidence"]) if answerable else None,
        "context_precision": context_precision(results, evidence_pages) if answerable else None,
        "top_score": round(results[0][1], 3),
        "retrieved": [
            {
                **location(doc.metadata),
                "score": round(score, 3),
                "correct": answerable and contains_evidence(doc.page_content, item["evidence"]),
            }
            for doc, score in results[:K]
        ],
    }
    row["answer"] = generate_answer(llm, item["question"], context)
    row["judge"] = judge(llm, item["question"], context, row["answer"], item["reference_answer"])
    row["verdict"], row["culprit"], row["note"] = diagnose(row)
    row["oracle"] = oracle_test(llm, row, chunks) if answerable and row["verdict"] != "pass" else None
    return row


def average(values):
    values = list(values)
    return round(sum(values) / len(values), 3) if values else None


def summarize(rows):
    answerable = [r for r in rows if r["answerable"]]
    ranks = [r["hit_rank"] for r in answerable]
    score = lambda label: SCORES.get(label, 0)
    return {
        "retrieval": {
            "recall_at_1": average(r is not None and r <= 1 for r in ranks),
            "recall_at_k": average(r is not None and r <= K for r in ranks),
            "recall_at_k_max": average(r is not None for r in ranks),
            "mrr": average(1 / r if r else 0 for r in ranks),
            "context_precision": average(r["context_precision"] for r in answerable),
        },
        "generation": {
            "faithfulness": average(score(r["judge"]["faithfulness"]) for r in rows),
            "relevancy": average(score(r["judge"]["relevancy"]) for r in rows),
            "correctness": average(score(r["judge"]["correctness"]) for r in rows),
        },
        "end_to_end": {
            verdict: sum(r["verdict"] == verdict for r in rows) for verdict in ("pass", "partial", "fail")
        }
        | {
            "culprit_retrieval": sum(r["culprit"] == "retrieval" for r in rows),
            "culprit_llm": sum(r["culprit"] == "llm" for r in rows),
        },
    }


def main():
    vectorstore = load_vectorstore()
    llm = get_llm()
    chunks = stored_chunks(vectorstore)
    golden = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))

    rows = []
    for item in golden:
        print(f"Evaluating {item['id']}: {item['question']}")
        rows.append(evaluate_row(vectorstore, llm, chunks, item))

    data = {
        "captured_on": date.today().isoformat(),
        "chat_model": os.environ["CHAT_MODEL"],
        "embedding_model": os.environ["EMBEDDING_MODEL"],
        "k": K,
        "k_max": K_MAX,
        "golden_size": len(rows),
        "answerable": sum(r["answerable"] for r in rows),
        **summarize(rows),
        "extraction": extraction_checks(chunks),
        "chunking": chunking_checks(chunks, golden),
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: data[k] for k in ("retrieval", "generation", "end_to_end")}, indent=1))
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
