from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path

import google.generativeai as genai

import config


def _load_normalizer():
    spec = importlib.util.spec_from_file_location(
        "normalization", config.NORMALIZATION_PATH
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.normalize_claim_value


_normalize = None


def _get_normalizer():
    global _normalize
    if _normalize is None:
        _normalize = _load_normalizer()
    return _normalize


_EN_PROMPT = """\
Based on the articles below, answer each question with ONE short token \
(word, number, year, surname, or abbreviation). \
Reply only with the answer. If not found, reply "none".

Articles:
{context}

Question 1 (c1): {c1}
Question 2 (c2): {c2}
Question 3 (c3): {c3}

Reply ONLY as JSON: {{"c1": "...", "c2": "...", "c3": "..."}}"""

_UK_PROMPT = """\
На основі статей нижче дай відповідь на кожне питання ОДНИМ коротким токеном \
(слово, число, рік, прізвище або абревіатура). \
Відповідай лише відповіддю. Якщо відповіді немає — "немає".

Статті:
{context}

Питання 1 (c1): {c1}
Питання 2 (c2): {c2}
Питання 3 (c3): {c3}

Відповідь ТІЛЬКИ у форматі JSON: {{"c1": "...", "c2": "...", "c3": "..."}}"""


def extract_answers(
    subquestions: dict[str, str],
    lang: str,
    top_urls: list[str],
    dense_indexer,
) -> dict[str, str]:
    context_parts: list[str] = []
    for i, url in enumerate(top_urls[: config.ANSWER_CONTEXT_N]):
        title = dense_indexer.get_article_title(url)
        text = dense_indexer.get_article_text(url)[:1000]
        context_parts.append(f"[{i+1}] {url} — {title}\n{text}")
    context = "\n\n".join(context_parts)

    template = _EN_PROMPT if lang == "en" else _UK_PROMPT
    prompt = template.format(
        context=context,
        c1=subquestions.get("c1", ""),
        c2=subquestions.get("c2", ""),
        c3=subquestions.get("c3", ""),
    )

    fallback = "none" if lang == "en" else "немає"
    raw_answers = {"c1": fallback, "c2": fallback, "c3": fallback}

    for attempt in range(3):
        try:
            model = genai.GenerativeModel(config.GEMINI_GEN_MODEL)
            response = model.generate_content(prompt)
            raw = response.text.strip()
            match = re.search(r"\{[^}]+\}", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
                for key in ("c1", "c2", "c3"):
                    if key in parsed and parsed[key]:
                        raw_answers[key] = str(parsed[key])
            break
        except Exception:
            if attempt < 2:
                time.sleep(2 ** attempt)

    normalize = _get_normalizer()
    return {k: normalize(v) for k, v in raw_answers.items()}
