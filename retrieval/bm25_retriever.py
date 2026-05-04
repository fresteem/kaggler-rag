from __future__ import annotations

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from retrieval.corpus_parser import Article

# IT slang normalization: maps variant spellings to canonical form.
# Applied to both index and query so BM25 matches across spelling variants.
_SLANG_NORM: dict[str, str] = {
    # Seniority levels (EN/UA/surzhyk variants)
    "junior": "junior", "джун": "junior", "джуніор": "junior",
    "middle": "middle", "мідл": "middle",
    "senior": "senior", "сеньор": "senior", "синіор": "senior",
    "lead": "lead", "лід": "lead", "тімлід": "lead", "teamlead": "lead",
    # Stack
    "backend": "backend", "бекенд": "backend", "бекенду": "backend",
    "frontend": "frontend", "фронтенд": "frontend",
    "devops": "devops", "девопс": "devops",
    "fullstack": "fullstack", "фулстек": "fullstack",
    # Work model
    "outsource": "outsource", "аутсорс": "outsource", "аутсорсинг": "outsource",
    "freelance": "freelance", "фриланс": "freelance", "фріланс": "freelance",
    "product": "product", "продукт": "product",
    # Common actions
    "deploy": "deploy", "деплой": "deploy",
    "sprint": "sprint", "спринт": "sprint",
    "crunch": "crunch", "кранч": "crunch",
    # Roles
    "developer": "developer", "розробник": "developer", "програміст": "developer",
    "розробники": "developer", "розробнику": "developer",
    "programmer": "developer",
}

# Ukrainian + English stopwords for IT text (tokens that hurt precision)
_STOPWORDS: frozenset[str] = frozenset({
    # Ukrainian function words
    "та", "що", "як", "це", "але", "або", "для", "при", "від", "до",
    "на", "не", "він", "вона", "вони", "ми", "ви", "я", "ти", "з",
    "у", "в", "і", "а", "по", "за", "про", "зі", "із", "же", "ж",
    "вже", "ще", "також", "може", "коли", "якщо", "тому", "тоді",
    "де", "там", "тут", "так", "ні", "все", "цей", "ця", "цих",
    "який", "яка", "яке", "які", "його", "її", "їх", "нас", "вас",
    "дуже", "більш", "менш", "більше", "менше", "навіть",
    # English function words
    "the", "a", "an", "is", "in", "of", "to", "and", "or", "for",
    "with", "that", "this", "are", "was", "be", "it", "as", "at",
    "by", "on", "we", "our", "not", "all", "can", "has", "have",
    "from", "will", "more", "also", "but", "been", "they", "their",
})

_CAMEL_RE = re.compile(r"([a-z])([A-Z])")
_WORD_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    # Split CamelCase: "TypeScript" → "type script"
    text = _CAMEL_RE.sub(r"\1 \2", text)
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text.lower()):
        if len(raw) < 2 or raw in _STOPWORDS:
            continue
        # Normalize slang / morphological variants to canonical form
        token = _SLANG_NORM.get(raw, raw)
        tokens.append(token)
    return tokens


class BM25Indexer:
    def __init__(self, articles: list[Article]) -> None:
        self._urls = [a.url for a in articles]
        corpus_texts = [f"{a.title} {a.tags} {a.text}" for a in articles]
        self._tokenized = [_tokenize(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(self._tokenized)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"urls": self._urls, "tokenized_corpus": self._tokenized}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BM25Indexer":
        data = json.loads(path.read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj._urls = data["urls"]
        obj._tokenized = data["tokenized_corpus"]
        obj._bm25 = BM25Okapi(obj._tokenized)
        return obj

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self._urls[i], float(s)) for i, s in ranked]
