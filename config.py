import os
from pathlib import Path

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

DATA_DIR = Path(os.getenv("DATA_DIR", str(Path(__file__).parent.parent / "ua-agent-builder-lab-dev-track")))
ARTICLES_PATH = DATA_DIR / "dou_articles.jsonl"
EXAMPLE_QUESTIONS_PATH = DATA_DIR / "example_questions.jsonl"
TEST_QUESTIONS_PATH = DATA_DIR / "test_questions.jsonl"
NORMALIZATION_PATH = DATA_DIR / "normalization.py"

INDEX_DIR = Path(os.getenv("INDEX_DIR", str(Path(__file__).parent.parent / "index")))
BM25_CORPUS_PATH = INDEX_DIR / "bm25_corpus.json"
FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
ARTICLE_META_PATH = INDEX_DIR / "article_meta.json"

SUBMISSION_PATH = Path(os.getenv("SUBMISSION_PATH", str(Path(__file__).parent.parent / "submission.csv")))

BM25_TOP_K = 50
DENSE_TOP_K = 50
RRF_K = 60
RERANK_TOP_N = 20
FINAL_TOP_K = 10
ANSWER_CONTEXT_N = 3
EMBEDDING_TEXT_LIMIT = 3000
EMBED_BATCH_SIZE = 20
EMBED_SLEEP_S = 4.0

GEMINI_EMBED_MODEL = "models/text-embedding-004"
GEMINI_GEN_MODEL = "gemini-2.0-flash"
