"""
rag_pipeline.py — HYBRID INTENT-AWARE KANNADA RAG PIPELINE

Changes vs original:
  ✔ MIN_SCORE check moved AFTER reranking (was a bug before)
  ✔ Hybrid retrieval: FAISS (dense) + BM25 (sparse) combined
  ✔ Query rewriter with synonym expansion
  ✔ Embedder singleton (no double load)
  ✔ Index cache (no repeated disk reads per query)
  ✔ avg_quality passed to answer generator
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import faiss

from functools import lru_cache
from typing import List, Dict

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from src.config import (
    INDEX_DIR, TOP_K, MIN_SCORE,
    MAX_CONTEXT_CHARS,
    INTENT_BOOST, KEYWORD_BOOST_PER_MATCH, MAX_KEYWORD_BOOST,
    DENSE_WEIGHT, SPARSE_WEIGHT,
)
from src.generate_answer_groq import generate_kannada_answer
from src.bm25_store import BM25Store
from src.build_faiss_index import get_embedder


# ── Intent classification ────────────────────────────────────

_INTENT_PATTERNS = [
    ("definition", [r"ಎಂದರೇನು", r"ವ್ಯಾಖ್ಯಾನ", r"ಅರ್ಥ", r"what is", r"definition"]),
    ("procedure",  [r"ಹೇಗೆ", r"ಯಾವ ರೀತಿ", r"steps", r"how to", r"process"]),
    ("benefits",   [r"ಪ್ರಯೋಜನ", r"ಲಾಭ", r"benefit", r"uses", r"advantages"]),
    ("comparison", [r"ವ್ಯತ್ಯಾಸ", r"difference", r"compare", r"\bvs\b"]),
    ("list",       [r"ಪ್ರಕಾರಗಳು", r"ಪಟ್ಟಿ", r"types", r"list"]),
    ("example",    [r"ಉದಾಹರಣೆ", r"example"]),
    ("formula",    [r"ಸೂತ್ರ", r"formula"]),
    ("cause",      [r"ಏಕೆ", r"ಕಾರಣ", r"why", r"reason"]),
    ("story",      [r"ಕಥೆ", r"what happened"]),
    ("explanation",[r"ವಿವರಣೆ", r"explain", r"describe"]),
]

_QUERY_EXPANSION = {
    "definition":  "what is definition meaning ಎಂದರೇನು ಅರ್ಥ",
    "procedure":   "how steps process ಹೇಗೆ ಯಾವ ರೀತಿ",
    "benefits":    "advantages uses benefits ಪ್ರಯೋಜನ ಲಾಭ",
    "comparison":  "difference compare vs ವ್ಯತ್ಯಾಸ",
    "list":        "types list components ಪ್ರಕಾರಗಳು",
    "example":     "example ಉದಾಹರಣೆ",
    "formula":     "formula calculate ಸೂತ್ರ",
    "cause":       "why reason cause ಏಕೆ ಕಾರಣ",
    "story":       "what happened story ಕಥೆ",
    "explanation": "explain describe ವಿವರಣೆ",
    "concept":     "what explain ಏನು",
}

_SYNONYMS = {
    "ಹೇಗೆ":    ["ಯಾವ ರೀತಿ", "ಪ್ರಕ್ರಿಯೆ"],
    "ಏಕೆ":     ["ಕಾರಣ", "ಯಾಕೆ"],
    "ಎಂದರೇನು": ["ವ್ಯಾಖ್ಯಾನ", "ಅರ್ಥ"],
}

import regex as re
import unicodedata


def classify_question(q: str) -> str:
    import re as _re
    q_lower = (q or "").lower()
    scores: Dict[str, float] = {}
    for intent, patterns in _INTENT_PATTERNS:
        score = sum(1.0 for p in patterns if _re.search(p, q_lower))
        if score > 0:
            scores[intent] = score
    return max(scores, key=scores.get) if scores else "concept"


def rewrite_query(question: str, qtype: str) -> str:
    """NFC-normalize, append synonyms, build structured embed text."""
    q = unicodedata.normalize("NFC", question)
    for kw, syns in _SYNONYMS.items():
        if kw in q:
            q += " " + " ".join(syns[:2])
    expansion = _QUERY_EXPANSION.get(qtype, "")
    return f"intent: {qtype} | questions: {expansion} | {q}"


def _normalize(text: str) -> str:
    return " ".join((text or "").strip().split())


# ── Index loading (cached) ───────────────────────────────────

@lru_cache(maxsize=8)
def _load_index(pdf_name: str):
    """Loads FAISS + BM25 + DataFrame. LRU-cached per pdf_name."""
    path = os.path.join(INDEX_DIR, pdf_name)

    faiss_path = os.path.join(path, "index.faiss")
    parquet_path = os.path.join(path, "chunks.parquet")

    if not os.path.exists(faiss_path):
        raise FileNotFoundError(f"FAISS index not found: {faiss_path}")
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"chunks.parquet not found: {parquet_path}")

    faiss_index = faiss.read_index(faiss_path)
    df          = pd.read_parquet(parquet_path)

    bm25 = BM25Store(path)
    try:
        bm25.load()
    except FileNotFoundError:
        print(f"⚠️ BM25 index not found for {pdf_name} — using dense-only")
        bm25 = None

    return faiss_index, bm25, df


# ── Hybrid retrieval ─────────────────────────────────────────

def _hybrid_search(query_embed_text: str, raw_query: str,
                   faiss_index, bm25, top_k: int) -> Dict[int, float]:
    """Returns {chunk_idx: combined_score}"""
    model = get_embedder()
    q_emb = model.encode(
        [query_embed_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # Dense (FAISS)
    scores_arr, ids_arr = faiss_index.search(q_emb, top_k * 3)
    dense: Dict[int, float] = {
        int(idx): float(sc)
        for sc, idx in zip(scores_arr[0], ids_arr[0])
        if idx != -1
    }

    # Sparse (BM25)
    sparse: Dict[int, float] = {}
    if bm25 is not None:
        raw_bm25 = bm25.search(raw_query, top_k * 3)
        max_bm25 = max((s for _, s in raw_bm25), default=1.0)
        max_bm25 = max(max_bm25, 1e-9)
        sparse   = {idx: sc / max_bm25 for idx, sc in raw_bm25}

    # Combine
    all_ids  = set(dense) | set(sparse)
    combined = {
        idx: DENSE_WEIGHT * dense.get(idx, 0.0) + SPARSE_WEIGHT * sparse.get(idx, 0.0)
        for idx in all_ids
    }
    return combined


# ── Reranking ────────────────────────────────────────────────

def _rerank(question: str, qtype: str, df: pd.DataFrame,
            combined: Dict[int, float]) -> List[Dict]:
    q_words = set(_normalize(question).lower().split())
    results = []

    for idx, base_score in combined.items():
        if idx < 0 or idx >= len(df):
            continue
        row   = df.iloc[int(idx)].to_dict()
        text  = row.get("text", "")
        ctype = row.get("chunk_type", "concept")
        if not text:
            continue

        score = base_score

        # Intent boost
        if ctype == qtype:
            score += INTENT_BOOST

        # Synthetic question overlap
        for sq in row.get("synthetic_questions", []):
            if len(set(sq.lower().split()) & q_words) >= 2:
                score += 0.05
                break

        # Keyword overlap
        kws     = {k.lower() for k in row.get("keywords", [])}
        overlap = len(kws & q_words)
        score  += min(overlap * KEYWORD_BOOST_PER_MATCH, MAX_KEYWORD_BOOST)

        # Page bias (earlier pages slightly preferred)
        page   = int(row.get("page", 1000))
        score += max(0, (50 - min(page, 50))) * 0.0005

        results.append({
            "text":        text,
            "score":       score,
            "page":        page,
            "chunk_type":  ctype,
            "lang_quality": float(row.get("lang_quality", 1.0)),
            "domain":      row.get("domain", "general"),
            "difficulty":  row.get("difficulty", "basic"),
        })

    return sorted(results, key=lambda x: -x["score"])


# ── Context builder ──────────────────────────────────────────

def _build_context(chunks: List[Dict]) -> str:
    ctx   = []
    total = 0
    for ch in chunks:
        block = f"[ಪುಟ {ch['page']} | {ch['chunk_type']}]\n{ch['text']}"
        if total + len(block) > MAX_CONTEXT_CHARS:
            break
        ctx.append(block)
        total += len(block)
    return "\n\n".join(ctx)


# ── Evaluation (lightweight) ─────────────────────────────────

def _eval_answer(answer: str, context: str) -> dict:
    kn_ratio = sum(1 for c in answer if '\u0C80' <= c <= '\u0CFF') / max(len(answer), 1)
    ans_words = set(answer.lower().split())
    ctx_words = set(context.lower().split())
    overlap   = len(ans_words & ctx_words) / max(len(ans_words), 1)
    return {
        "kannada_ratio":   round(kn_ratio, 3),
        "context_overlap": round(overlap, 3),
        "quality":         "good" if kn_ratio > 0.4 and overlap > 0.1 else "low",
        "should_retry":    kn_ratio < 0.1,
    }


# ── MAIN RAG FUNCTION ────────────────────────────────────────

def get_rag_answer(question: str, pdf_name: str) -> dict:
    """
    Returns:
        {
            "answer":       str,
            "intent":       str,
            "quality":      str,
            "chunks_used":  int,
            "domain":       str,
        }
    """
    if not question:
        return {"answer": "ಪ್ರಶ್ನೆ ಖಾಲಿಯಾಗಿದೆ.", "intent": "none",
                "quality": "none", "chunks_used": 0, "domain": "none"}

    pdf_name = os.path.splitext(pdf_name.strip())[0]

    try:
        faiss_index, bm25, df = _load_index(pdf_name)
    except Exception as e:
        print(f"❌ Index load error: {e}")
        return {"answer": "🚫 ಇಂಡೆಕ್ಸ್ ಲಭ್ಯವಿಲ್ಲ.", "intent": "none",
                "quality": "none", "chunks_used": 0, "domain": "none"}

    qtype          = classify_question(question)
    query_text     = rewrite_query(question, qtype)
    combined       = _hybrid_search(query_text, question, faiss_index, bm25, TOP_K)
    ranked         = _rerank(question, qtype, df, combined)

    # ✔ MIN_SCORE now applied AFTER reranking
    ranked = [r for r in ranked if r["score"] >= MIN_SCORE]

    if not ranked:
        return {"answer": "ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ",
                "intent": qtype, "quality": "no_match", "chunks_used": 0,
                "domain": "none"}

    top_chunks   = ranked[:TOP_K]
    avg_quality  = sum(ch["lang_quality"] for ch in top_chunks) / len(top_chunks)
    context      = _build_context(top_chunks)
    domain       = top_chunks[0].get("domain", "general")

    if not context:
        return {"answer": "ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ",
                "intent": qtype, "quality": "no_match", "chunks_used": 0,
                "domain": domain}

    answer = generate_kannada_answer(question, context, avg_quality)

    eval_r = _eval_answer(answer, context)
    if eval_r["should_retry"]:
        answer = "ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ"

    return {
        "answer":      answer,
        "intent":      qtype,
        "quality":     eval_r["quality"],
        "chunks_used": len(top_chunks),
        "domain":      domain,
    }