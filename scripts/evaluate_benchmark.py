"""
Benchmark script:
1. Compares BM25 vs Semantic Search (Top-3 / Hit@3) on questions from ask_questions.py.
2. Runs RAG (cached in cache/rag_cache.json) across questions + refusal checks.
3. Compares RAG vs LLM-alone (from cache/qa_cache.json) and writes cache/benchmark_table.md.

Run from repo root: python scripts/evaluate_benchmark.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semantic_search as ss  # noqa: E402
from rag_answer import RAGPipeline  # noqa: E402
from ask_questions import QUESTIONS, load_cache as load_llm_cache  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_CACHE_FILE = PROJECT_ROOT / "cache" / "rag_cache.json"
REPORT_FILE = PROJECT_ROOT / "cache" / "benchmark_table.md"

# Question IDs considered refusal / out-of-scope checks (at least 3)
REFUSAL_IDS = {9, 10, 11}

# Optional: fill in expected chunk_ids per question ID to compute exact Hit@3 (0 or 1)
EXPECTED_CHUNKS: dict[int, set[str]] = {}


def load_rag_cache() -> dict:
    if RAG_CACHE_FILE.exists():
        with open(RAG_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_rag_cache(cache: dict) -> None:
    RAG_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RAG_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


class BM25Retriever:
    def __init__(self, metadata: list[dict]):
        self.metadata = metadata
        corpus = [
            ss.tokenize(
                f"{c.get('title', '')} {c.get('search_text') or c.get('text', '')}"
            )
            for c in metadata
        ]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        q_tokens = ss.content_tokens(query) or ss.tokenize(query)
        scores = self.bm25.get_scores(q_tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "chunk_id": self.metadata[int(i)]["chunk_id"],
                "title": self.metadata[int(i)].get("title", ""),
                "score": round(float(scores[int(i)]), 4),
            }
            for i in top_idx
            if scores[int(i)] > 0
        ]


def main():
    rag = RAGPipeline(top_k=3)
    bm25 = BM25Retriever(rag.metadata)
    rag_cache = load_rag_cache()
    llm_cache = load_llm_cache()

    rows = []

    for q_id, question in QUESTIONS.items():
        is_refusal = q_id in REFUSAL_IDS
        key = str(q_id)

        bm25_hits = bm25.search(question, top_k=3)
        bm25_ids = [h["chunk_id"] for h in bm25_hits]

        sem_out = rag.retrieve(question)
        sem_ids = [r["chunk"]["chunk_id"] for r in sem_out["results"]]

        if key in rag_cache:
            rag_entry = rag_cache[key]
            print(f"Q{q_id}: [RAG CACHE HIT]")
        else:
            print(f"Q{q_id}: [RUNNING RAG PIPELINE]")
            res = rag.answer(question)
            rag_entry = {
                "question": question,
                "status": res["status"],
                "answer": res["answer"],
                "chunk_ids": res["chunk_ids"],
                "warnings": res["warnings"],
                "total_tokens": res["total_tokens"],
                "finish_reason": res["finish_reason"],
            }
            rag_cache[key] = rag_entry
            save_rag_cache(rag_cache)
            if res["status"] == "ok":
                time.sleep(20)

        llm_entry = llm_cache.get(key, {})
        llm_text = (llm_entry.get("answer") or "Non exécuté (lancer ask_questions.py)").replace("\n", " ")[:120]
        rag_text = rag_entry["answer"].replace("\n", " ")[:120]

        gold = EXPECTED_CHUNKS.get(q_id)
        bm25_hit3 = int(bool(gold & set(bm25_ids))) if gold else "N/A"
        sem_hit3 = int(bool(gold & set(sem_ids))) if gold else "N/A"

        tag = "Refus" if is_refusal else "Question"
        rows.append(
            f"| Q{q_id} ({tag}) | `{', '.join(bm25_ids) or 'aucun'}` (Hit@3={bm25_hit3}) "
            f"| `{', '.join(sem_ids) or sem_out['status']}` (Hit@3={sem_hit3}) "
            f"| **{rag_entry['status']}**: {rag_text}... "
            f"| {llm_text}... |"
        )

    header = (
        "| Question | BM25 (Top-3) | Sémantique (Top-3) | RAG (Après Embedding) | LLM Seul (Référence) |\n"
        "|---|---|---|---|---|\n"
    )
    table_md = header + "\n".join(rows)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(table_md, encoding="utf-8")
    print("\n" + table_md)
    print(f"\nSaved RAG cache to: {RAG_CACHE_FILE}")
    print(f"Saved table to:     {REPORT_FILE}")


if __name__ == "__main__":
    main()