import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.vector_store import VectorStore
from backend.groq_client import GroqClient
from backend.ingest import process_document

store = VectorStore(index_dir="index")
groq_client: GroqClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global groq_client
    loaded = store.load()
    print(f"VectorStore loaded from disk: {loaded} ({len(store.chunks)} chunks)")

    # Preload semantic model at startup so the first upload/search is fast
    store.semantic._load_model()
    print("Semantic model preloaded.")

    groq_client = GroqClient()
    yield


app = FastAPI(title="MicroRAG Server", lifespan=lifespan)

os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
def serve_home():
    """Serves the main HTML page."""
    index_path = os.path.join("frontend", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="frontend/index.html not found.")
    return FileResponse(index_path)


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(500),
    overlap: int = Form(80),
):
    """
    Ingests a .pdf, .txt, or .md file, appends (or replaces) it in the
    multi-document VectorStore, persists to disk, and returns stats.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="Invalid chunking parameters: overlap must be >= 0 and less than chunk_size.",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    t0 = time.perf_counter()
    try:
        chunks = await run_in_threadpool(
            process_document,
            file_bytes=file_bytes,
            filename=file.filename,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process document: {e}")

    t1 = time.perf_counter()
    print(f"[Upload] Parsed '{file.filename}' into {len(chunks)} chunks in {t1 - t0:.2f}s")

    try:
        await run_in_threadpool(store.add_document, chunks, file.filename)
        await run_in_threadpool(store.save)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to build/save index: {e}")

    t2 = time.perf_counter()
    print(f"[Upload] Indexed & saved in {t2 - t1:.2f}s (total: {t2 - t0:.2f}s)")

    total_chunks = len(chunks)
    avg_size = (
        round(sum(c["char_count"] for c in chunks) / total_chunks, 1)
        if total_chunks > 0
        else 0.0
    )

    return {
        "filename": file.filename,
        "total_chunks": total_chunks,
        "average_chunk_size": avg_size,
        "timing_seconds": {
            "parse": round(t1 - t0, 2),
            "index_and_save": round(t2 - t1, 2),
            "total": round(t2 - t0, 2),
        },
        "chunks": chunks,
        "documents": store.list_documents(),
    }


@app.get("/documents")
def get_documents():
    """Returns all currently indexed documents and their chunk counts."""
    return {
        "total_chunks": len(store.chunks),
        "documents": store.list_documents(),
    }


@app.delete("/documents/{filename:path}")
async def delete_document(filename: str):
    """Deletes a document's chunks and vectors from the index and persists the change."""
    removed = await run_in_threadpool(store.delete_document, filename)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")

    await run_in_threadpool(store.save)
    return {
        "deleted": filename,
        "total_chunks": len(store.chunks),
        "documents": store.list_documents(),
    }


class ChatRequest(BaseModel):
    query: str
    mode: str = "hybrid"
    top_k: int = 3
    alpha: float = 0.6
    filename: str | None = None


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
            filename=req.filename,
        )
        answer = groq_client.generate_answer(req.query, retrieved_chunks)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "answer": answer,
        "mode": req.mode,
        "sources": retrieved_chunks,
    }