from __future__ import annotations

import config


def rrf_fusion(
    bm25_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    k: int = config.RRF_K,
    top_n: int = config.RERANK_TOP_N,
) -> list[str]:
    all_urls = list({url for url, _ in bm25_results + dense_results})
    penalty = max(len(bm25_results), len(dense_results), 1)

    bm25_rank = {url: rank for rank, (url, _) in enumerate(bm25_results)}
    dense_rank = {url: rank for rank, (url, _) in enumerate(dense_results)}

    scores: dict[str, float] = {
        url: 1.0 / (k + bm25_rank.get(url, penalty)) + 1.0 / (k + dense_rank.get(url, penalty))
        for url in all_urls
    }
    return [url for url, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]]
