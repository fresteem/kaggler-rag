"""
Online step: run RAG pipeline on test questions, produce submission.csv.

Usage:
    GEMINI_API_KEY=<key> python 02_run_pipeline.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config
import google.generativeai as genai
from retrieval.bm25_retriever import BM25Indexer
from retrieval.dense_retriever import DenseIndexer
from retrieval.fusion import rrf_fusion
from retrieval.query_expander import expand_query
from retrieval.mmr import mmr_select
from generation.reranker import rerank
from generation.answer_extractor import extract_answers


def run_pipeline(
    question: str,
    subquestions: dict[str, str],
    lang: str,
    bm25: BM25Indexer,
    dense: DenseIndexer,
) -> tuple[list[str], dict[str, str]]:
    # Step 1: Expand query to handle slang, surzhyk, CamelCase tech terms, multilingual
    expanded_query = expand_query(question, subquestions, lang=lang)

    # Step 2: Dual retrieval on expanded query
    bm25_results = bm25.search(expanded_query, top_k=config.BM25_TOP_K)
    dense_results = dense.search(expanded_query, top_k=config.DENSE_TOP_K)

    # Step 3: RRF fusion → top-20 candidates
    candidates = rrf_fusion(bm25_results, dense_results)

    # Step 4: MMR to diversify (prevents 10 near-identical articles on same subtopic)
    query_vec = dense.embed_query(expanded_query)
    candidate_vecs = dense.get_vectors_for(candidates)
    diverse_candidates = mmr_select(
        query_vec, candidates, candidate_vecs,
        top_n=config.RERANK_TOP_N, lambda_=0.7,
    )

    # Step 5: Gemini reranker → top-10 URLs
    top_urls = rerank(question, diverse_candidates, dense, lang=lang)

    # Step 6: Answer extraction
    answers = extract_answers(subquestions, lang, top_urls, dense)

    return top_urls, answers


def main() -> None:
    if not config.GEMINI_API_KEY:
        raise SystemExit("Set GEMINI_API_KEY environment variable")

    genai.configure(api_key=config.GEMINI_API_KEY)

    print("Loading indices...")
    bm25 = BM25Indexer.load(config.BM25_CORPUS_PATH)
    dense = DenseIndexer.load(config.FAISS_INDEX_PATH, config.ARTICLE_META_PATH)
    print("  indices loaded")

    questions = []
    with open(config.TEST_QUESTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    print(f"  {len(questions)} test questions")

    rows: list[dict] = []
    for i, q in enumerate(questions):
        qid = q["question_id"]
        lang = q.get("lang", "uk")
        subquestions = q.get("subquestions", {})
        print(f"[{i+1}/{len(questions)}] {qid} ({lang})", flush=True)

        try:
            urls, answers = run_pipeline(q["question"], subquestions, lang, bm25, dense)
        except Exception as exc:
            print(f"  ERROR: {exc}")
            fallback = "none" if lang == "en" else "немає"
            urls = []
            answers = {"c1": fallback, "c2": fallback, "c3": fallback}

        rows.append({
            "question_id": qid,
            "source_urls": "|".join(urls),
            "c1": answers.get("c1", ""),
            "c2": answers.get("c2", ""),
            "c3": answers.get("c3", ""),
        })

        time.sleep(1)

    with open(config.SUBMISSION_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "source_urls", "c1", "c2", "c3"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSubmission saved → {config.SUBMISSION_PATH}")


if __name__ == "__main__":
    main()
