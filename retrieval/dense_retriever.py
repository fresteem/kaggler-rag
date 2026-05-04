from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
import google.generativeai as genai

import config
from retrieval.corpus_parser import Article, build_index_text


def _embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    result = genai.embed_content(
        model=config.GEMINI_EMBED_MODEL,
        content=texts,
        task_type=task_type,
    )
    embeddings = result["embedding"]
    # SDK returns flat list[float] for single string input, list[list[float]] for list input.
    # We always pass a list, but guard against both shapes for safety.
    if embeddings and not isinstance(embeddings[0], list):
        return [embeddings]
    return embeddings


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


class DenseIndexer:
    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._urls: list[str] = []
        self._meta: list[dict] = []

    def build(self, articles: list[Article], sleep_s: float = config.EMBED_SLEEP_S) -> None:
        genai.configure(api_key=config.GEMINI_API_KEY)
        batch_size = config.EMBED_BATCH_SIZE
        all_vectors: list[list[float]] = []

        for i in range(0, len(articles), batch_size):
            batch = articles[i : i + batch_size]
            texts = [build_index_text(a, config.EMBEDDING_TEXT_LIMIT) for a in batch]
            vecs = _embed_texts(texts, "RETRIEVAL_DOCUMENT")
            all_vectors.extend(vecs)
            print(f"  embedded {min(i + batch_size, len(articles))}/{len(articles)}")
            if i + batch_size < len(articles):
                time.sleep(sleep_s)

        matrix = _normalize(np.array(all_vectors, dtype=np.float32))
        self._index = faiss.IndexFlatIP(matrix.shape[1])
        self._index.add(matrix)
        self._urls = [a.url for a in articles]
        self._meta = [
            {"idx": a.idx, "url": a.url, "title": a.title, "text": a.text, "tags": a.tags}
            for a in articles
        ]

    def save(self, index_path: Path, meta_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_path))
        meta_path.write_text(
            json.dumps(self._meta, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_path: Path, meta_path: Path) -> "DenseIndexer":
        obj = cls()
        obj._index = faiss.read_index(str(index_path))
        obj._meta = json.loads(meta_path.read_text(encoding="utf-8"))
        obj._urls = [m["url"] for m in obj._meta]
        return obj

    def embed_query(self, query: str) -> list[float]:
        genai.configure(api_key=config.GEMINI_API_KEY)
        return _embed_texts([query], "RETRIEVAL_QUERY")[0]

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        vec = self.embed_query(query)
        matrix = _normalize(np.array([vec], dtype=np.float32))
        scores, indices = self._index.search(matrix, top_k)
        return [
            (self._urls[idx], float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx >= 0
        ]

    def get_vectors_for(self, urls: list[str]) -> dict[str, list[float]]:
        """Return stored embedding vectors for the given URLs (for MMR)."""
        url_to_idx = {m["url"]: m["idx"] for m in self._meta}
        result: dict[str, list[float]] = {}
        for url in urls:
            idx = url_to_idx.get(url)
            if idx is not None and 0 <= idx < self._index.ntotal:
                vec = self._index.reconstruct(idx)
                result[url] = vec.tolist()
        return result

    def get_article_text(self, url: str) -> str:
        for m in self._meta:
            if m["url"] == url:
                return m.get("text", "")
        return ""

    def get_article_title(self, url: str) -> str:
        for m in self._meta:
            if m["url"] == url:
                return m.get("title", "")
        return ""
