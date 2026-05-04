from __future__ import annotations

import json
import re
import time

import google.generativeai as genai

import config

_UK_PROMPT = (
    "Питання: {question}\n\n"
    "Нижче {n} фрагментів статей з DOU.ua. "
    "Поверни JSON-масив індексів (0-based) найрелевантніших статей. "
    "Максимум {top_n} індексів, від найкращого до найгіршого.\n\n"
    "{passages}\n\n"
    "Відповідь (тільки JSON-масив цілих чисел):"
)

_EN_PROMPT = (
    "Question: {question}\n\n"
    "Below are {n} article excerpts from DOU.ua. "
    "Return a JSON array of indices (0-based) of the most relevant articles. "
    "At most {top_n} indices, from most to least relevant.\n\n"
    "{passages}\n\n"
    "Answer (JSON array of integers only):"
)


def rerank(
    question: str,
    candidates: list[str],
    dense_indexer,
    lang: str = "uk",
    top_n: int = config.FINAL_TOP_K,
) -> list[str]:
    if len(candidates) <= top_n:
        return candidates

    passages_lines: list[str] = []
    for i, url in enumerate(candidates):
        title = dense_indexer.get_article_title(url)
        text = dense_indexer.get_article_text(url)[:300]
        passages_lines.append(f"[{i}] {title}: {text}")

    template = _EN_PROMPT if lang == "en" else _UK_PROMPT
    prompt = template.format(
        question=question,
        n=len(candidates),
        top_n=top_n,
        passages="\n".join(passages_lines),
    )

    for attempt in range(3):
        try:
            model = genai.GenerativeModel(config.GEMINI_GEN_MODEL)
            response = model.generate_content(prompt)
            raw = response.text.strip()
            match = re.search(r"\[[\d\s,]+\]", raw)
            if match:
                indices = json.loads(match.group())
                valid = [
                    candidates[i]
                    for i in indices
                    if isinstance(i, int) and 0 <= i < len(candidates)
                ]
                if valid:
                    return valid[:top_n]
            break
        except Exception:
            if attempt < 2:
                time.sleep(2 ** attempt)

    return candidates[:top_n]
