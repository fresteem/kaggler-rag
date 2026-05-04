"""
Gemini-based query expansion for multilingual IT corpus.

Handles: Ukrainian/English mix, IT slang, surzhyk transliterations,
CamelCase tech terms, morphological variants.
"""
from __future__ import annotations

import time

import google.generativeai as genai

import config

_UK_EXPAND_PROMPT = """\
Ти — експерт з українського IT-ринку та DOU.ua.

Питання для пошуку в корпусі статей DOU:
"{question}"

Уточнювальні підпитання: {subquestions}

Твоє завдання: сформуй розширений пошуковий запит, який допоможе знайти \
релевантні статті. Врахуй:
- Синоніми IT-сленгу: джун=junior, мідл=middle, сеньор=senior=синіор, \
тімлід=tech lead, аутсорс=outsource, фриланс=фріланс=freelance, \
бекенд=backend, фронтенд=frontend, девопс=devops, деплой=deploy
- Можливий суржик та транслітерації
- Варіанти написання технічних термінів (CamelCase та lowercase)
- Важливі ключові слова з підпитань

Поверни 8-12 ключових слів/фраз через кому, що найкраще описують тему \
для пошуку. Тільки ключові слова, без пояснень."""

_EN_EXPAND_PROMPT = """\
You are an expert on the Ukrainian IT market and DOU.ua articles.

Search question: "{question}"
Subquestions: {subquestions}

Generate 8-12 search keywords/phrases that will help find relevant articles. Consider:
- Ukrainian IT slang equivalents: джун=junior, мідл=middle, сеньор=senior, \
аутсорс=outsource, фриланс=freelance, бекенд=backend, фронтенд=frontend
- Both Ukrainian and English variants of technical terms
- Key entities from the subquestions

Return only comma-separated keywords, no explanations."""


def expand_query(
    question: str,
    subquestions: dict[str, str],
    lang: str = "uk",
) -> str:
    """
    Returns expanded query string combining original question + Gemini-generated keywords.
    Falls back to simple concatenation on API failure.
    """
    subq_str = "; ".join(f"{k}: {v}" for k, v in subquestions.items())
    template = _EN_EXPAND_PROMPT if lang == "en" else _UK_EXPAND_PROMPT

    prompt = template.format(question=question, subquestions=subq_str)

    for attempt in range(3):
        try:
            model = genai.GenerativeModel(config.GEMINI_GEN_MODEL)
            response = model.generate_content(prompt)
            keywords = response.text.strip()
            # Combine: original question + subquestions + Gemini keywords
            base = f"{question} {subq_str}"
            return f"{base} {keywords}"
        except Exception:
            if attempt < 2:
                time.sleep(2 ** attempt)

    # Fallback: original question + subquestions concatenated
    return f"{question} {subq_str}"
