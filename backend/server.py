import json
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.vector_store import VectorStore
from backend.groq_client import GroqClient
from backend.ingest import process_document

app = FastAPI(title="Custom RAG Server")

# Mount the frontend folder so the browser can load CSS and JS from /static/...
os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

store = VectorStore(index_dir="index")
groq_client: GroqClient | None = None

@app.get("/")
def serve_home():
    """Serves the main HTML page."""
    index_path = os.path.join("frontend", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(
            status_code=404,
            detail="frontend/index.html not found. Create it in the next step."
        )
    return FileResponse(index_path)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global groq_client
    # 1. Reload saved index from disk if it exists
    loaded = store.load()
    print(f"VectorStore loaded from disk: {loaded} ({len(store.chunks)} chunks)")

    # 2. Initialize Groq client once at startup
    groq_client = GroqClient()
    yield

@app.post("/upload")
async def upload_document(file: UploadFile = File(...),chunk_size: int = Form(500),overlap: int = Form(80)):
    """
    Receives an uploaded .pdf, .txt, or .md file, runs the Phase 1 ingestion
    pipeline, saves the chunks to index/chunks.json, and returns summary stats.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    file_bytes = await file.read()

    try:
        chunks = process_document(
            file_bytes=file_bytes,
            filename=file.filename,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Persist chunks to disk for inspection and for Phase 2 (Embeddings)
    os.makedirs("index", exist_ok=True)
    output_path = os.path.join("index", "chunks.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    total_chunks = len(chunks)
    avg_size = (
        round(sum(c["char_count"] for c in chunks) / total_chunks, 1)
        if total_chunks > 0
        else 0.0
    )
    
    store.build_index(chunks)
    store.save()

    return {
        "filename": file.filename,
        "total_chunks": total_chunks,
        "average_chunk_size": avg_size,
        "chunks": chunks,
    }

class ChatRequest(BaseModel):
    query: str
    mode: str = "hybrid"   # "tfidf", "semantic", or "hybrid"
    top_k: int = 3
    alpha: float = 0.6


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if not store.chunks:
        raise HTTPException(status_code=400, detail="No document indexed yet. Upload a file first.")

    try:
        retrieved_chunks = store.search(
            query=req.query,
            top_k=req.top_k,
            mode=req.mode,
            alpha=req.alpha,
        )
        answer = groq_client.generate_answer(req.query, retrieved_chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "answer": answer,
        "mode": req.mode,
        "sources": retrieved_chunks,
    }
    
app = FastAPI(lifespan=lifespan)