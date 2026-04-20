# Kannada Voice RAG System 🎙️📄

## Overview

This project is a Retrieval-Augmented Generation (RAG) system for Kannada documents. It allows users to upload PDFs, ask questions, and receive accurate answers grounded in the document, with optional voice output.

## Features

* 📄 PDF upload and processing
* 🔍 Smart text extraction (OCR fallback for scanned PDFs)
* 🧠 Semantic search using embeddings
* 🤖 Context-aware answer generation
* 🗣️ Kannada Text-to-Speech output

## Tech Stack

* FastAPI
* FAISS
* SentenceTransformers (E5 multilingual)
* Groq (LLaMA 3.1)
* Tesseract OCR
* Edge TTS

## How It Works

1. Upload PDF
2. Extract & clean Kannada text
3. Convert text into embeddings
4. Store in FAISS index
5. Retrieve relevant chunks for queries
6. Generate answer using LLM
7. Convert answer to Kannada speech

## Run Locally

```bash
backend
venv\Scripts\activate.bat
uvicorn main:app --reload

frontend
npm run dev

```

