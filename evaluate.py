"""
Local evaluation on example_questions.jsonl.

Usage:
    GEMINI_API_KEY=<key> python evaluate.py [--bm25-only]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config
import google.generativeai as genai
from retrieval.bm25_retriever import BM25Indexer
from retrieval.dense_retriever import DenseIndexer
from retrieval.fusion import rrf_fusion
from generation.reranker import rerank
from generation.answer_extractor import extract_answers


def compute_f1(predicted: list[str], ground_truth: list[str]) -> float:
    p_set = set(predicted)
    g_set = set(ground_truth)
    if not p_set or not g_set:
        return 0.0
    precision = len(p_set & g_set) / len(p_set)
    recall = len(p_set & g_set) / len(g_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def load_normalizer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("normalization", config.NORMALIZATION_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.claim_match


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bm25-only", action="store_true", help="Skip dense retrieval")
    args = parser.parse_args()

    if not args.bm25_only and not config.GEMINI_API_KEY:
        raise SystemExit("Set GEMINI_API_KEY environment variable (or use --bm25-only)")

    if config.GEMINI_API_KEY:
        genai.configure(api_key=config.GEMINI_API_KEY)
    claim_match = load_normalizer()

    print("Loading indices...")
    bm25 = BM25Indexer.load(config.BM25_CORPUS_PATH)
    dense = None if args.bm25_only else DenseIndexer.load(config.FAISS_INDEX_PATH, config.ARTICLE_META_PATH)

    examples = []
    with open(config.EXAMPLE_QUESTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    print(f"Evaluating on {len(examples)} examples...\n")

    total_f1 = 0.0
    total_claim = 0.0

    for i, ex in enumerate(examples):
        qid = ex["question_id"]
        lang = ex.get("lang", "uk")
        subquestions = ex.get("subquestions", {})
        gt_urls = ex.get("gt_urls", [])
        sub_answers = ex.get("sub_answers", {})

        query = ex["question"] + " " + " ".join(subquestions.values())

        bm25_results = bm25.search(query, config.BM25_TOP_K)
        if dense:
            dense_results = dense.search(query, config.DENSE_TOP_K)
            candidates = rrf_fusion(bm25_results, dense_results)
            top_urls = rerank(ex["question"], candidates, dense)
        else:
            top_urls = [url for url, _ in bm25_results[: config.FINAL_TOP_K]]

        answers = extract_answers(subquestions, lang, top_urls, dense or _BM25DenseProxy(bm25))

        f1 = compute_f1(top_urls, gt_urls)
        correct = sum(
            claim_match(answers.get(k, ""), sub_answers.get(k, ""))
            for k in ("c1", "c2", "c3")
        )
        claim_acc = correct / 3
        row_score = 0.7 * f1 + 0.3 * claim_acc
        total_f1 += f1
        total_claim += claim_acc

        print(f"[{i+1:3d}] {qid}  F1={f1:.3f}  claim={claim_acc:.3f}  row={row_score:.3f}")

    n = len(examples)
    avg_f1 = total_f1 / n
    avg_claim = total_claim / n
    final_score = 0.7 * avg_f1 + 0.3 * avg_claim
    print(f"\n{'='*50}")
    print(f"RetrievalF1:   {avg_f1:.4f}")
    print(f"ClaimAccuracy: {avg_claim:.4f}")
    print(f"FINAL SCORE:   {final_score:.4f}")


class _BM25DenseProxy:
    """Minimal proxy so answer_extractor can call get_text/get_title without dense index."""
    def __init__(self, bm25: BM25Indexer) -> None:
        self._bm25 = bm25

    def get_text(self, url: str) -> str:
        return ""

    def get_title(self, url: str) -> str:
        return ""


if __name__ == "__main__":
    main()
