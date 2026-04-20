"""
main.py — FINAL KANNADA RAG API

✔ Upload PDF → process → index
✔ Query → intent-aware RAG answer
✔ TTS support (Kannada voice)
✔ Robust error handling
✔ Production ready
"""

import os
import sys
import shutil
from fastapi import FastAPI, UploadFile, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ─────────────────────────────────────────────────────────────
# Setup project path
# ─────────────────────────────────────────────────────────────
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

# ─────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────
from rag_pipeline import get_rag_answer
from src.ingest_pdf import process_pdf
from src.build_faiss_index import build_index_for_pdf
from src.config import DATA_RAW_DIR, AUDIO_DIR

# Optional TTS (safe import)
try:
    from tts_service import generate_kannada_voice
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
# App init
# ─────────────────────────────────────────────────────────────
app = FastAPI(title="🌸 Kannada RAG API")

# Ensure folders exist
os.makedirs(DATA_RAW_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

# Serve audio files
app.mount("/audio", StaticFiles(directory=AUDIO_DIR), name="audio")

# CORS (allow all — adjust in prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    pdf: str


# ─────────────────────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────────────────────
@app.get("/ping")
def ping():
    return {"status": "ok", "message": "Kannada RAG running 🚀"}


@app.get("/")
def root():
    return {"message": "🌸 Kannada RAG API ready. Visit /docs"}


# ─────────────────────────────────────────────────────────────
# Upload + Process + Index
# ─────────────────────────────────────────────────────────────
@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile):

    try:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF allowed")

        filename = os.path.basename(file.filename)
        pdf_path = os.path.join(DATA_RAW_DIR, filename)

        # Save file
        with open(pdf_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        print(f"\n📄 Uploaded: {filename}")

        base = os.path.splitext(filename)[0]

        # ── PROCESS ──
        print("⚙️ Processing PDF...")
        process_pdf(filename)

        # ── INDEX ──
        print("📦 Building FAISS index...")
        build_index_for_pdf(base)

        return {
            "status": "success",
            "message": f"{filename} processed & indexed",
            "pdf_name": base
        }

    except HTTPException:
        raise

    except Exception as e:
        print("❌ Upload error:", e)
        raise HTTPException(status_code=500, detail="Upload failed")


# ─────────────────────────────────────────────────────────────
# Query endpoint
# ─────────────────────────────────────────────────────────────
@app.post("/query")
async def query(req: QueryRequest):

    try:
        question = (req.question or "").strip()
        pdf_name = os.path.splitext(req.pdf)[0].strip()

        if not question:
            raise HTTPException(status_code=400, detail="Empty question")

        print(f"\n❓ Q: {question}")
        print(f"📘 PDF: {pdf_name}")

        # ✅ FIX: get_rag_answer returns a dict — extract the answer string
        result = get_rag_answer(question, pdf_name)
        answer_text = result.get("answer", "ಕ್ಷಮಿಸಿ, ಮಾಹಿತಿ ದೊರೆಯಲಿಲ್ಲ.")

        return {
            "answer": answer_text,
            "intent": result.get("intent", ""),
            "quality": result.get("quality", ""),
            "chunks_used": result.get("chunks_used", 0),
            "domain": result.get("domain", ""),
        }

    except HTTPException:
        raise

    except Exception as e:
        print("❌ Query error:", e)
        raise HTTPException(status_code=500, detail="Query failed")


# ─────────────────────────────────────────────────────────────
# TTS (Optional)
# ─────────────────────────────────────────────────────────────
@app.post("/tts")
async def tts(request: Request):

    if not TTS_AVAILABLE:
        raise HTTPException(status_code=500, detail="TTS not available")

    try:
        body = await request.json()
        text = (body.get("text") or "").strip()

        if not text:
            raise HTTPException(status_code=400, detail="Empty text")

        audio_path = await generate_kannada_voice(text)

        filename = os.path.basename(audio_path)
        base_url = str(request.base_url).rstrip("/")

        return {
            "url": f"{base_url}/audio/{filename}"
        }

    except HTTPException:
        raise

    except Exception as e:
        print("❌ TTS error:", e)
        raise HTTPException(status_code=500, detail="TTS failed")