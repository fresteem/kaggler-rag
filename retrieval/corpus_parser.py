from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Article:
    idx: int
    url: str
    title: str
    text: str
    tags: str


def _extract_schema_b(obj: dict) -> tuple[str, str]:
    """Schema B: 'text' field is pre-joined string (99.97% of corpus)."""
    text = obj.get("text", "")
    tags_raw = obj.get("tags", [])
    if isinstance(tags_raw, list):
        tags = ", ".join(t if isinstance(t, str) else t.get("name", "") for t in tags_raw)
    else:
        tags = str(tags_raw)
    return text, tags


def _extract_schema_a(obj: dict) -> tuple[str, str]:
    """Schema A: 'body' is array of typed blocks (1 article in corpus)."""
    blocks = obj.get("body", [])
    parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("text")]
    text = "\n".join(parts)
    tags_raw = obj.get("tags", [])
    tags = ", ".join(t.get("name", "") for t in tags_raw if isinstance(t, dict))
    return text, tags


def parse_corpus(path: Path) -> list[Article]:
    articles: list[Article] = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            url = obj.get("url", "")
            title = obj.get("title", "")
            if "text" in obj:
                text, tags = _extract_schema_b(obj)
            else:
                text, tags = _extract_schema_a(obj)
            articles.append(Article(idx=idx, url=url, title=title, text=text, tags=tags))
    return articles


def build_index_text(article: Article, text_limit: int = 3000) -> str:
    parts: list[str] = []
    if article.title:
        parts.append(article.title)
    if article.tags:
        parts.append(article.tags)
    parts.append(article.text[:text_limit])
    return "\n\n".join(parts)
