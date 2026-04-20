"""
src/config.py — KANNADA RAG CONFIG
"""

import os
import pathlib
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent

# ── Directories ──────────────────────────────────────────────
DATA_RAW_DIR       = str(BASE_DIR / "data" / "raw")
DATA_PROCESSED_DIR = str(BASE_DIR / "data" / "processed")
AUDIO_DIR          = str(BASE_DIR / "data" / "audio")
INDEX_DIR          = str(BASE_DIR / "index" / "faiss")

# ── Embedding model ──────────────────────────────────────────
EMBED_MODEL = "l3cube-pune/kannada-sentence-bert-nli"

# ── Indic NLP resources ──────────────────────────────────────
INDIC_NLP_RESOURCES = str(BASE_DIR / "src" / "indic_resources")

# ── Chunking ─────────────────────────────────────────────────
CHUNK_SIZE        = 900
CHUNK_OVERLAP     = 2          # number of sentences to carry over
MIN_CHUNK_CHARS   = 80
MIN_KANNADA_RATIO = 0.20

# ── OCR ──────────────────────────────────────────────────────
OCR_DPI               = 400
OCR_MIN_KANNADA_CHARS = 30
OCR_MAX_WORKERS       = 4
OCR_TIMEOUT           = 300

# ── Retrieval ────────────────────────────────────────────────
TOP_K             = 5
MIN_SCORE         = 0.30       # lowered — threshold now applied AFTER reranking
MAX_CONTEXT_CHARS = 3200

# ── Reranking weights ────────────────────────────────────────
INTENT_BOOST            = 0.18
KEYWORD_BOOST_PER_MATCH = 0.02
MAX_KEYWORD_BOOST       = 0.08

# ── Hybrid retrieval weights ────────────────────────────────
DENSE_WEIGHT  = 0.65
SPARSE_WEIGHT = 0.35

# ── LLM ──────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── Offline mode ────────────────────────────────────────────
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault(
    "SENTENCE_TRANSFORMERS_HOME",
    str(BASE_DIR / "models")
)

# ── Create dirs ──────────────────────────────────────────────
for _p in [DATA_RAW_DIR, DATA_PROCESSED_DIR, AUDIO_DIR, INDEX_DIR]:
    os.makedirs(_p, exist_ok=True)

print("📦 Config loaded")
print(f"   RAW:       {DATA_RAW_DIR}")
print(f"   PROCESSED: {DATA_PROCESSED_DIR}")
print(f"   INDEX:     {INDEX_DIR}")
print(f"   MODEL:     {EMBED_MODEL}")