import json
import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.ingest import process_document

app = FastAPI(title="Custom RAG Server")

# Mount the frontend folder so the browser can load CSS and JS from /static/...
os.makedirs("frontend", exist_ok=True)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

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