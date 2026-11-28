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

def clean_text(raw_text: str) -> str:
    """
    Normalizes raw extracted text by expanding PDF ligatures, removing
    invisible characters, rejoining hyphenated line breaks, and collapsing whitespace.
    """
    # 1. Replace common PDF ligatures so keyword and semantic searches match normal words
    ligatures = {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "ft",
        "ﬆ": "st",
    }
    text = raw_text
    for ligature, replacement in ligatures.items():
        text = text.replace(ligature, replacement)

    # 2. Remove invisible PDF artifacts (soft hyphens, zero-width spaces, non-breaking spaces)
    text = text.replace("\xad", "").replace("\u200b", "").replace("\u00a0", " ")

    # 3. Rejoin words split across lines with a hyphen (e.g., "classifi-\ncation" -> "classification")
    text = re.sub(r"-\s*\n\s*", "", text)

    # 4. Replace remaining newlines and tabs with a single space
    text = re.sub(r"[\r\n\t]+", " ", text)

    # 5. Collapse multiple consecutive spaces into one and trim ends
    text = re.sub(r" {2,}", " ", text)
    return text.strip()