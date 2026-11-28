import io 
import re 
import os 
from pypdf import PdfReader

def load_document(file_bytes: bytes, filename: str) -> list[dict]:
    """
    Loads raw bytes from a .txt, .md, or .pdf file and returns a list of
    page dictionaries: [{"page_number": int, "text": str}, ...].
    """
    _, ext = os.path.splitext(filename)
    ext = ext.lower()

    pages = []

    if ext in (".txt", ".md"):
        text = file_bytes.decode("utf-8", errors="ignore").strip()
        if text:
            pages.append({"page_number": 1, "text": text})

    elif ext == ".pdf":
        # Wrap raw bytes in an in-memory binary stream so PdfReader can read it without saving to disk
        pdf_stream = io.BytesIO(file_bytes)
        reader = PdfReader(pdf_stream)

        for page_num, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append({"page_number": page_num, "text": extracted})

    else:
        raise ValueError(f"Unsupported file type '{ext}'. Only .txt, .md, and .pdf are supported.")

    if not pages:
        raise ValueError(f"No readable text found in '{filename}'. (Scanned image PDFs are not supported without OCR.)")

    return pages
