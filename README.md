# MicroRAG

**A multi-document Retrieval-Augmented Generation (RAG) engine you can read from upload to answer.**

MicroRAG is a full-stack RAG system built from scratch without orchestration frameworks or external vector databases. It splits documents on sentence boundaries, computes dual **TF-IDF** and **384-dimensional MiniLM** embeddings, performs hybrid similarity search using pure **NumPy** matrix multiplication, and generates grounded, cited answers via the **Groq API**.

---

## Features

- **Pure-NumPy Hybrid Retrieval:** Blends exact keyword matching (TF-IDF) with dense semantic similarity (`all-MiniLM-L6-v2`) using a tunable $\alpha$ weight, or runs either mode standalone (`hybrid`, `semantic`, `tfidf`).
- **Multi-Document Indexing & Filtering:** Upload multiple `.pdf`, `.txt`, and `.md` files. New uploads append incrementally via `np.vstack` without re-embedding existing documents, deletions prune rows via NumPy boolean masks, and queries can target all files or a single document.
- **Sentence-Aware Chunking:** Configurable `chunk_size` and `overlap` windows snap to sentence boundaries and preserve page numbers alongside collision-free IDs (`filename::chunk_id`).
- **Zero-Database Disk Persistence:** Automatically saves and reloads `chunks.json`, `tfidf_vocab.json`, `tfidf_vectors.npy`, and `semantic_vectors.npy` across server restarts.
- **Grounded Answers with Citations:** Prompts Groq to answer strictly from retrieved context and cite chunk IDs, expandable in the chat UI with similarity scores and source excerpts.
- **Interactive Landing Page & Live Workspace:**
  - **Embedding-Space Canvas:** Interactive HTML5 `<canvas>` hero visualization where your cursor acts as a live query vector, highlighting its $K$ nearest neighbors in real time.
  - **Animated Retrieval Trace & Pipeline:** Scroll-triggered architecture walkthrough and dual-bar score breakdown comparing semantic vs. TF-IDF contributions.
  - **Live Inspector & Chat Controls:** Inspect generated chunks, manage indexed files, and tune `Document`, `Mode`, `Top-K`, and `Alpha` on the fly.

---

## Architecture

MicroRAG processes documents and queries through four transparent stages:

```text
[PDF / TXT / MD]
       │
       ▼
1. Smart Chunking        ──► Overlapping windows snapped to sentence endings
       │
       ▼
2. Dual Embeddings       ──► Sparse TF-IDF vectors + 384-dim MiniLM vectors
       │
       ▼
3. NumPy Hybrid Scoring  ──► score = α · (M_sem @ q_sem) + (1 - α) · (M_tfidf @ q_tfidf)
       │
       ▼
4. Cited Groq Answers    ──► Top-K chunks sent to Groq with strict citation prompting
```

---

## Project Structure

```text
MicroRAG/
├── backend/
│   ├── ingest.py          # PDF/TXT/MD text extraction & sentence-aware chunking
│   ├── embedder.py        # Custom TF-IDF & sentence-transformers MiniLM embedders
│   ├── vector_store.py    # Pure-NumPy multi-document store, hybrid search & persistence
│   ├── groq_client.py     # Groq Chat Completions client & context formatter
│   └── server.py          # Non-blocking FastAPI routes & static file serving
├── frontend/
│   ├── index.html         # Product landing page & two-panel RAG workspace
│   ├── style.css          # Editorial light theme, responsive grid & scroll animations
│   └── app.js             # Upload/chat API handlers, scroll spy & nearest-neighbor canvas
├── index/                 # Auto-generated local vector index (.npy and .json files)
├── .env                   # Local environment variables (GROQ_API_KEY)
├── .gitignore
└── requirements.txt
```

---

## Module & Function Reference

### 1. `backend/ingest.py` — Document Parsing & Chunking
- **`process_document(file_bytes, filename, chunk_size, overlap)`**: Detects the file extension (`.pdf`, `.txt`, or `.md`), extracts raw text (preserving per-page boundaries for PDFs via `pypdf`), and splits the text into overlapping windows snapped to sentence endings. Returns a list of chunk dictionaries containing `chunk_id`, `text`, `page_number`, and `char_count`.

### 2. `backend/embedder.py` — Dual Embedding Engines
- **`l2_normalize(vectors)`**: Scales vector rows to unit L2 norm so subsequent dot-product matrix multiplications directly yield cosine similarity scores.
- **`TFIDFEmbedder.embed_documents(texts)`**: Tokenizes all document chunks, builds the corpus vocabulary and inverse document frequency (IDF) weights, and returns an L2-normalized TF-IDF matrix.
- **`TFIDFEmbedder.embed_query(query)`**: Projects an incoming search query into the fitted TF-IDF vocabulary space and normalizes the resulting vector.
- **`TFIDFEmbedder.save(filepath)` / `load(filepath)`**: Serializes and reloads the fitted vocabulary dictionary and IDF weights to/from `tfidf_vocab.json`.
- **`SemanticEmbedder._load_model()`**: Lazily loads and caches the `all-MiniLM-L6-v2` transformer model via `sentence-transformers`.
- **`SemanticEmbedder.embed_documents(texts)`**: Encodes document chunks in batches into a 384-dimensional L2-normalized float32 NumPy matrix.
- **`SemanticEmbedder.embed_query(query)`**: Encodes a single user query string into a 384-dimensional unit vector.

### 3. `backend/vector_store.py` — Pure-NumPy Multi-Document Vector Store
- **`VectorStore.__init__(index_dir)`**: Initializes storage paths (`index/`), in-memory chunk metadata, and instances of `TFIDFEmbedder` and `SemanticEmbedder`.
- **`VectorStore._paths`**: Property returning `pathlib.Path` references for `chunks.json`, `tfidf_vocab.json`, `tfidf_vectors.npy`, and `semantic_vectors.npy`.
- **`VectorStore._refit_tfidf()`**: Rebuilds the TF-IDF vocabulary and matrix across all currently indexed chunks whenever documents are added or removed.
- **`VectorStore.add_document(chunks, filename)`**: Replaces any prior version of `filename`, stamps chunks with collision-free IDs (`filename::chunk_id`), embeds only the new chunks semantically, stacks them onto `semantic_matrix` via `np.vstack`, and refits TF-IDF.
- **`VectorStore.delete_document(filename, _refit=True)`**: Removes all chunks and matrix rows matching `filename` using a NumPy boolean mask (`semantic_matrix[keep_mask]`) without re-embedding remaining documents.
- **`VectorStore.list_documents()`**: Counts chunks per filename using `collections.Counter` and returns a summary list of indexed documents.
- **`VectorStore.save()` / `load()`**: Persists all chunks, vocabulary, and `.npy` matrices to disk (or removes stale files if the store is emptied) and reloads them on server startup.
- **`VectorStore.search(query, top_k, mode, alpha, filename)`**: Optionally slices matrix rows to a single `filename`, computes `tfidf`, `semantic`, or $\alpha$-weighted `hybrid` dot-product scores, and returns the top-$K$ ranked chunks with similarity scores.

### 4. `backend/groq_client.py` — LLM Generation & Citation Grounding
- **`GroqClient.__init__(model)`**: Reads `GROQ_API_KEY` from `.env` and configures the target Groq model.
- **`GroqClient._build_context(chunks, max_chars)`**: Formats retrieved chunks with `[chunk_id | Page X]` headers while capping total character length (`max_chars`) to stay within Groq free-tier token-per-minute limits.
- **`GroqClient.generate_answer(query, retrieved_chunks, temperature, max_tokens)`**: Sends a strict grounding system prompt, formatted context block, and user query to Groq's OpenAI-compatible Chat Completions endpoint, returning an answer with inline chunk citations.

### 5. `backend/server.py` — FastAPI Backend
- **`lifespan(app)`**: Startup lifecycle hook that loads any existing index from disk (`store.load()`), preloads `all-MiniLM-L6-v2` into memory so the first upload is fast, and initializes `GroqClient`.
- **`serve_home()` (`GET /`)**: Serves the main landing page and workspace (`frontend/index.html`).
- **`upload_document(file, chunk_size, overlap)` (`POST /upload`)**: Validates upload parameters, offloads CPU-heavy parsing, indexing, and saving to worker threads via `run_in_threadpool`, logs stage timings, and returns chunk stats.
- **`get_documents()` (`GET /documents`)**: Returns the total chunk count and list of all indexed documents.
- **`delete_document(filename)` (`DELETE /documents/{filename}`)**: Deletes a specific document from `VectorStore` and persists the updated index to disk.
- **`chat(req)` (`POST /chat`)**: Executes `store.search()` with the requested `mode`, `top_k`, `alpha`, and optional `filename` filter, then returns the Groq-generated answer alongside the source chunks.

### 6. `frontend/app.js` — Interactive UI & Canvas Visualizations
- **`loadDocuments()` / `renderDocuments(documents)`**: Fetches `/documents` on load and after mutations, updating both the left-panel indexed document list and the right-panel document filter dropdown.
- **`deleteDoc(filename)`**: Sends a `DELETE /documents/{filename}` request when a user clicks `✕` on an indexed document and updates the UI.
- **Upload Form Handler (`submit`)**: Submits `FormData` to `POST /upload`, displays ingestion timing feedback, and refreshes the document list and chunk inspector.
- **`renderChunks(chunks)` / `showStatus(text, isError)`**: Renders chunk inspection cards (`chunk_id`, page number, character count, text) and status banners.
- **Chat Form Handler (`submit`) & `appendMessage(role, text, sources, mode)`**: Posts queries to `POST /chat`, renders user and assistant chat bubbles, and attaches expandable `<details>` citation accordions with similarity scores.
- **`escapeHtml(str)`**: Escapes HTML special characters (`&`, `<`, `>`) before rendering user content or document text in the DOM.
- **Page Chrome & Product-Page Controllers**:
  - **Scroll Progress & Spy:** Updates `#scroll-progress` via `requestAnimationFrame` and highlights active `.nav-links` using `IntersectionObserver`.
  - **Trace & Pipeline Animations:** Animates dual semantic/TF-IDF score bars, counts up hybrid scores, and fills the `.pipeline` connector line as the user scrolls.
  - **Engine Status Monitor:** Uses a `MutationObserver` on `#doc-list` to refresh the top-bar chunk count badge from `/documents`.
  - **Embedding-Space Canvas (`#hero-canvas`):** Renders clustered vector nodes on an HTML5 `<canvas>` where the mouse cursor acts as a live query vector, connecting and numbering its $K$ nearest neighbors in real time[cite: 1].

---

## Quickstart

### 1. Clone and activate a virtual environment
```bash
git clone <your-repo-url>
cd MicroRAG
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Configure your Groq API key
Create a `.env` file in the project root:
```env
GROQ_API_KEY=gsk_your_actual_key_here
```

### 4. Start the server
```bash
python -m uvicorn backend.server:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser to explore the landing page and live workspace.

---

## Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **Vector Math & ML:** NumPy, `sentence-transformers` (`all-MiniLM-L6-v2`), `pypdf`
- **LLM Inference:** Groq API
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (Canvas API, `IntersectionObserver`, `MutationObserver`)