"""
Maximal Marginal Relevance (MMR) for diverse candidate selection.

Prevents returning 10 near-duplicate articles on the same subtopic,
which is common in DOU.ua where a theme is revisited across multiple articles.
"""
from __future__ import annotations

import numpy as np


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def mmr_select(
    query_vec: list[float],
    candidate_urls: list[str],
    candidate_vecs: dict[str, list[float]],
    top_n: int = 10,
    lambda_: float = 0.7,
) -> list[str]:
    """
    Select top_n URLs balancing relevance to query and diversity among selected.

    lambda_=1.0 → pure relevance ranking (no diversity)
    lambda_=0.0 → pure diversity (no relevance)
    lambda_=0.7 → recommended: prioritise relevance but avoid near-duplicates
    """
    if len(candidate_urls) <= top_n:
        return candidate_urls

    q = np.array(query_vec, dtype=np.float32)
    vecs = {url: np.array(v, dtype=np.float32) for url, v in candidate_vecs.items()
            if url in candidate_urls}

    remaining = [u for u in candidate_urls if u in vecs]
    selected: list[str] = []

    while remaining and len(selected) < top_n:
        best_url: str | None = None
        best_score = float("-inf")

        for url in remaining:
            vec = vecs[url]
            relevance = _cosine_sim(q, vec)

            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(_cosine_sim(vec, vecs[s]) for s in selected if s in vecs)

            score = lambda_ * relevance - (1 - lambda_) * redundancy
            if score > best_score:
                best_score = score
                best_url = url

        if best_url:
            selected.append(best_url)
            remaining.remove(best_url)

    # Append any candidates that had no vector (should not happen, but safety)
    for url in candidate_urls:
        if url not in selected and len(selected) < top_n:
            selected.append(url)

    return selected
