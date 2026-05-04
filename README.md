# Kaggler RAG — UA Agent Builder Lab

RAG-пайплайн для змагання [UA Agent Builder Lab](https://www.kaggle.com/) на DOU.ua корпусі.  
Вхід: `dou_articles.jsonl` + `test_questions.jsonl`. Вихід: `submission.csv` з форматом `question_id | source_urls | c1 | c2 | c3`.

---

## Як це працює

```
dou_articles.jsonl
        ↓
   corpus_parser       ← парсить JSONL, два схема-варіанти
        ↓
  BM25Indexer  +  DenseIndexer (Gemini text-embedding-004 + FAISS)
        ↓
  [збережено в ./index/]

test_questions.jsonl
        ↓
  query_expander       ← Gemini розширює запит (слленг, сурчик, CamelCase)
        ↓
  BM25 search  +  dense search   (top-50 кожен)
        ↓
  rrf_fusion           ← Reciprocal Rank Fusion → top-20
        ↓
  mmr_select           ← Maximal Marginal Relevance → top-20 (без дублів)
        ↓
  rerank               ← Gemini LLM reranker → top-10 URLs
        ↓
  extract_answers      ← Gemini витягує c1/c2/c3 (один токен кожен)
        ↓
  normalization        ← нормалізація числових/текстових токенів
        ↓
  submission.csv
```

---

## Передумови

- Python 3.10+
- [Gemini API key](https://aistudio.google.com/app/apikey) (безкоштовний tier достатній)
- Файли змагання з Kaggle:
  - `ua-agent-builder-lab-dev-track/dou_articles.jsonl`
  - `ua-agent-builder-lab-dev-track/test_questions.jsonl`
  - `ua-agent-builder-lab-dev-track/example_questions.jsonl`
  - `ua-agent-builder-lab-dev-track/normalization.py`

---

## Встановлення

```bash
git clone https://github.com/your-org/kaggler-rag.git
cd kaggler-rag

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## Налаштування

```bash
cp .env.example .env
# відкрий .env і встав свій GEMINI_API_KEY
```

Поклади файли змагання поруч з папкою проекту:

```
kaggler-rag/
ua-agent-builder-lab-dev-track/
    dou_articles.jsonl
    test_questions.jsonl
    example_questions.jsonl
    normalization.py
```

---

## Запуск

### Крок 1 — Побудова індексу (один раз, ~15 хв на free tier)

```bash
GEMINI_API_KEY=<your-key> python 01_build_index.py
```

Створює `./index/`:
- `bm25_corpus.json` — токенізований BM25 індекс
- `faiss.index` + `article_meta.json` — dense FAISS індекс

### Крок 2 — Генерація submission

```bash
GEMINI_API_KEY=<your-key> python 02_run_pipeline.py
```

Зберігає `submission.csv` — готовий для завантаження на Kaggle.

---

## Оцінка якості (локально)

```bash
GEMINI_API_KEY=<your-key> python evaluate.py

# Швидко без dense (тільки BM25, безкоштовно):
python evaluate.py --bm25-only
```

Виводить:
```
RetrievalF1:   0.XXXX
ClaimAccuracy: 0.XXXX
FINAL SCORE:   0.XXXX   (0.7 × F1 + 0.3 × ClaimAccuracy)
```

---

## Структура проекту

```
kaggler-rag/
├── 01_build_index.py          # Офлайн: парсинг + BM25 + FAISS
├── 02_run_pipeline.py         # Онлайн: RAG на test_questions → submission.csv
├── evaluate.py                # Локальна оцінка на example_questions
├── normalization.py           # Нормалізація claim-токенів (числа, текст)
├── config.py                  # Всі константи та шляхи
├── requirements.txt
├── .env.example
│
├── retrieval/
│   ├── corpus_parser.py       # Парсить dou_articles.jsonl (два схема-варіанти)
│   ├── bm25_retriever.py      # BM25Okapi з нормалізацією IT-сленгу
│   ├── dense_retriever.py     # FAISS + Gemini embeddings
│   ├── fusion.py              # Reciprocal Rank Fusion (BM25 + dense)
│   ├── mmr.py                 # Maximal Marginal Relevance (диверсифікація)
│   └── query_expander.py      # Gemini-розширення запиту
│
└── generation/
    ├── reranker.py            # Gemini LLM reranker → top-10 URLs
    └── answer_extractor.py    # Gemini витягує c1/c2/c3 з контексту
```

---

## Формат submission.csv

```
question_id,source_urls,c1,c2,c3
q_000,https://dou.ua/a/|https://dou.ua/b/,2023,senior,60%
```

- `source_urls` — до 10 URL через `|`
- `c1`/`c2`/`c3` — один короткий токен (число, рік, слово, абревіатура)

---

## Ключові технічні деталі

**Retrieval:**
- BM25Okapi з нормалізацією IT-сленгу (джун↔junior, мідл↔middle, аутсорс↔outsource тощо)
- Dense: Gemini `text-embedding-004` + FAISS IndexFlatIP (cosine similarity)
- RRF (k=60) об'єднує обидва ранки
- MMR (λ=0.7) прибирає дублікати тем

**Generation:**
- Query expansion через `gemini-2.0-flash` — обробляє суржик, CamelCase, варіанти написання
- LLM reranker: Gemini вибирає top-10 з 20 кандидатів
- Answer extraction: Gemini відповідає одним токеном на кожне з 3 підпитань
- Нормалізація: числа (1,000 → 1000, 3.5% → 3.5%), текст (unicode, пунктуація)

---

## Ліцензія

MIT
