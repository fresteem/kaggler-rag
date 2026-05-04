"""
Offline step: parse corpus, build BM25 + FAISS indices.
Run once before inference.

Usage:
    GEMINI_API_KEY=<key> python 01_build_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import config
import google.generativeai as genai
from retrieval.corpus_parser import parse_corpus
from retrieval.bm25_retriever import BM25Indexer
from retrieval.dense_retriever import DenseIndexer


def main() -> None:
    if not config.GEMINI_API_KEY:
        raise SystemExit("Set GEMINI_API_KEY environment variable")

    genai.configure(api_key=config.GEMINI_API_KEY)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Parsing corpus: {config.ARTICLES_PATH}")
    articles = parse_corpus(config.ARTICLES_PATH)
    print(f"  {len(articles)} articles loaded")

    print("Building BM25 index...")
    bm25 = BM25Indexer(articles)
    bm25.save(config.BM25_CORPUS_PATH)
    print(f"  saved → {config.BM25_CORPUS_PATH}")

    print("Building FAISS dense index (this takes ~15 min on free Gemini tier)...")
    dense = DenseIndexer()
    dense.build(articles)
    dense.save(config.FAISS_INDEX_PATH, config.ARTICLE_META_PATH)
    print(f"  saved → {config.FAISS_INDEX_PATH}, {config.ARTICLE_META_PATH}")

    print("Done. Index ready.")


if __name__ == "__main__":
    main()
