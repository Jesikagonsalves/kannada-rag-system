"""
src/build_faiss_index.py — FAISS + BM25 INDEXING FOR KANNADA RAG

Changes vs original:
  ✔ Embedder singleton (no double-load)
  ✔ BM25 index built alongside FAISS
  ✔ New chunk fields (domain, difficulty, lang_quality) preserved
"""

import os
import json
import numpy as np
import pandas as pd
import faiss

from src.config import DATA_PROCESSED_DIR, INDEX_DIR, EMBED_MODEL
from src.bm25_store import BM25Store

# ── Singleton embedder ───────────────────────────────────────
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        print(f"🔹 Loading embedder: {EMBED_MODEL}")
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


os.makedirs(INDEX_DIR, exist_ok=True)


# ── Helpers ──────────────────────────────────────────────────

def _normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.strip().split())


def _build_embed_text(row: dict) -> str:
    embed = row.get("embed_text", "")
    if embed and len(embed.strip()) > 30:
        return _normalize_text(embed)
    # Fallback for old JSONL without embed_text
    parts = [f"intent: {row.get('chunk_type', 'concept')}"]
    sq = row.get("synthetic_questions", [])
    if sq:
        parts.append("questions: " + " ".join(sq[:5]))
    kw = row.get("keywords", [])
    if kw:
        parts.append("keywords: " + ", ".join(kw[:10]))
    parts.append(row.get("text", ""))
    return _normalize_text(" | ".join(parts))


# ── FAISS index selector ──────────────────────────────────────

def _choose_faiss_index(embs: np.ndarray):
    n, dim = embs.shape
    if n < 2000:
        print("⚡ FAISS: IndexFlatIP (exact)")
        return faiss.IndexFlatIP(dim), "flat"
    elif n < 15000:
        print("⚡ FAISS: HNSW")
        idx = faiss.IndexHNSWFlat(dim, 32)
        idx.hnsw.efConstruction = 40
        idx.hnsw.efSearch       = 64
        return idx, "hnsw"
    else:
        print("⚡ FAISS: IVF (large dataset)")
        quantizer = faiss.IndexFlatIP(dim)
        nlist     = max(32, min(int(np.sqrt(n)), 512))
        idx       = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        print("🔧 Training IVF...")
        idx.train(embs)
        idx.nprobe = min(10, nlist)
        return idx, "ivf"


# ── Main build ───────────────────────────────────────────────

def build_index_for_pdf(pdf_base: str):
    pdf_base  = os.path.splitext((pdf_base or "").strip())[0]
    jsonl_path = os.path.join(DATA_PROCESSED_DIR, f"{pdf_base}.jsonl")

    if not os.path.exists(jsonl_path):
        print(f"❌ Missing: {jsonl_path}")
        return

    print(f"\n📦 Building index: {pdf_base}")

    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            try:
                rows.append(json.loads(line.strip()))
            except Exception as e:
                print(f"⚠️ Skipping line {i}: {e}")

    if not rows:
        print("❌ No chunks found")
        return

    df = pd.DataFrame(rows)
    df["text"] = df["text"].fillna("").astype(str).apply(_normalize_text)
    df = df[df["text"].str.len() > 50].reset_index(drop=True)

    before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"🧹 Removed {before - after} duplicates")

    if df.empty:
        print("❌ No valid chunks after cleaning")
        return

    df["embed_text"] = df.apply(lambda r: _build_embed_text(r.to_dict()), axis=1)

    print(f"🔹 Encoding {len(df)} chunks...")
    model = get_embedder()
    embeddings = model.encode(
        df["embed_text"].tolist(),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    )

    if embeddings is None or len(embeddings) == 0:
        print("❌ Embedding failed")
        return

    faiss_index, index_type = _choose_faiss_index(embeddings)
    faiss_index.add(embeddings)

    pdf_dir = os.path.join(INDEX_DIR, pdf_base)
    os.makedirs(pdf_dir, exist_ok=True)

    # Save FAISS
    faiss.write_index(faiss_index, os.path.join(pdf_dir, "index.faiss"))
    np.save(os.path.join(pdf_dir, "idmap.npy"), df.index.values)

    # Save metadata (drop embed_text to save space)
    save_cols = [c for c in df.columns if c != "embed_text"]
    df[save_cols].to_parquet(os.path.join(pdf_dir, "chunks.parquet"), index=False)

    # Save index meta
    with open(os.path.join(pdf_dir, "index_meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "index_type":      index_type,
            "embedding_model": EMBED_MODEL,
            "num_chunks":      len(df),
        }, f, ensure_ascii=False, indent=2)

    # Build + save BM25
    bm25 = BM25Store(pdf_dir)
    bm25.build(df["text"].tolist())

    print(f"✅ Index ready: {pdf_dir}")
    print(f"   chunks={len(df)}  faiss={index_type}  bm25=✓")


# ── Build all ────────────────────────────────────────────────

def build_all():
    files = [f for f in os.listdir(DATA_PROCESSED_DIR) if f.endswith(".jsonl")]
    if not files:
        print("⚠️ No processed files found")
        return
    for f in files:
        build_index_for_pdf(f.replace(".jsonl", ""))


if __name__ == "__main__":
    build_all()