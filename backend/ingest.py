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

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """
    Splits cleaned text into overlapping chunks using a sliding window.
    Snaps chunk boundaries to the nearest sentence ending (or word boundary)
    to avoid cutting ideas or words in half.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size

        # If we've reached or passed the end of the text, grab the remainder and stop
        if end >= text_len:
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        # 1. Try to snap backward to a sentence boundary within the last 20% of the chunk
        lookback_limit = start + int(chunk_size * 0.8)
        best_split = -1

        for sep in (". ", "? ", "! "):
            pos = text.rfind(sep, lookback_limit, end)
            if pos != -1:
                # Include the punctuation mark itself in the current chunk
                best_split = max(best_split, pos + 1)

        if best_split != -1:
            end = best_split
        else:
            # 2. Fallback: snap backward to the last space so we don't split a word in half
            space_pos = text.rfind(" ", start, end)
            if space_pos > start:
                end = space_pos

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Advance the window with overlap, ensuring forward progress
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks

def process_document(file_bytes: bytes,filename: str,chunk_size: int = 500,overlap: int = 80,) -> list[dict]:
    """
    Orchestrates the full Phase 1 pipeline:
    load_document -> clean_text -> chunk_text -> attach metadata.
    """
    pages = load_document(file_bytes, filename)
    all_chunks = []

    for page in pages:
        page_num = page["page_number"]
        cleaned = clean_text(page["text"])
        text_chunks = chunk_text(cleaned, chunk_size=chunk_size, overlap=overlap)

        for idx, chunk in enumerate(text_chunks):
            all_chunks.append({
                "chunk_id": f"{filename}_p{page_num}_c{idx}",
                "source_file": filename,
                "page_number": page_num,
                "text": chunk,
                "char_count": len(chunk),
            })

    return all_chunks


if __name__ == "__main__":
    # Quick terminal test: put any .txt, .md, or .pdf file in data/ and update the filename below
    sample_filename = "D:/Users/johan/Documents/Code/projects/MicroRAG/data/sample.pdf"
    sample_path = os.path.join("data", sample_filename)

    if not os.path.exists(sample_path):
        print(f"Place a test file at '{sample_path}' and re-run.")
    else:
        with open(sample_path, "rb") as f:
            raw_bytes = f.read()

        result_chunks = process_document(raw_bytes, sample_filename, chunk_size=500, overlap=80)
        print(f"Total chunks created: {len(result_chunks)}\n")

        for c in result_chunks:
            print(f"--- {c['chunk_id']} (Page {c['page_number']}, {c['char_count']} chars) ---")
            print(c["text"])
            print()