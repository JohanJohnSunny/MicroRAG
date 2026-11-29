import json
from collections import Counter
from pathlib import Path
import numpy as np

from backend.embedder import TFIDFEmbedder, SemanticEmbedder


class VectorStore:
    """
    Pure-NumPy multi-document vector store.
    Supports incremental semantic indexing (np.vstack), boolean-mask deletion,
    corpus-wide TF-IDF refitting, and optional per-document search filtering.
    """

    def __init__(self, index_dir: str = "index"):
        self.index_dir = Path(index_dir)
        self.chunks: list[dict] = []
        self.tfidf = TFIDFEmbedder()
        self.semantic = SemanticEmbedder()
        self.tfidf_matrix: np.ndarray | None = None
        self.semantic_matrix: np.ndarray | None = None

    @property
    def _paths(self) -> dict[str, Path]:
        return {
            "chunks": self.index_dir / "chunks.json",
            "vocab": self.index_dir / "tfidf_vocab.json",
            "tfidf": self.index_dir / "tfidf_vectors.npy",
            "semantic": self.index_dir / "semantic_vectors.npy",
        }

    def _refit_tfidf(self) -> None:
        """Recomputes TF-IDF vocabulary and matrix across all currently stored chunks."""
        self.tfidf = TFIDFEmbedder()
        if not self.chunks:
            self.tfidf_matrix = None
            return

        texts = [c["text"] for c in self.chunks]
        self.tfidf_matrix = self.tfidf.embed_documents(texts)

    def add_document(self, chunks: list[dict], filename: str) -> None:
        """
        Adds a document's chunks to the index.
        If `filename` already exists, replaces its old chunks without refitting TF-IDF twice.
        """
        if not chunks:
            raise ValueError("Cannot add an empty list of chunks.")

        # Drop old rows for this filename if re-uploading, deferring TF-IDF refit until the end
        if any(c.get("filename") == filename for c in self.chunks):
            self.delete_document(filename, _refit=False)

        # Tag chunks with filename and collision-free chunk_id
        prefix = f"{filename}::"
        tagged_chunks = []
        for c in chunks:
            chunk_copy = dict(c)
            chunk_copy["filename"] = filename
            if not str(chunk_copy["chunk_id"]).startswith(prefix):
                chunk_copy["chunk_id"] = f"{prefix}{chunk_copy['chunk_id']}"
            tagged_chunks.append(chunk_copy)

        # Embed only the new chunks semantically and stack onto the existing matrix
        new_sem_matrix = self.semantic.embed_documents([c["text"] for c in tagged_chunks])
        if self.semantic_matrix is None or not self.chunks:
            self.semantic_matrix = new_sem_matrix
        else:
            self.semantic_matrix = np.vstack((self.semantic_matrix, new_sem_matrix))

        self.chunks.extend(tagged_chunks)
        self._refit_tfidf()

    def delete_document(self, filename: str, _refit: bool = True) -> bool:
        """
        Removes all chunks and vectors belonging to `filename`.
        Returns True if removed, False if `filename` was not found.
        """
        if not self.chunks:
            return False

        keep_mask = np.array([c.get("filename") != filename for c in self.chunks], dtype=bool)
        if keep_mask.all():
            return False

        self.chunks = [c for c, keep in zip(self.chunks, keep_mask) if keep]

        if not self.chunks:
            self.semantic_matrix = None
            self.tfidf_matrix = None
            self.tfidf = TFIDFEmbedder()
        else:
            self.semantic_matrix = self.semantic_matrix[keep_mask]
            if _refit:
                self._refit_tfidf()

        return True

    def list_documents(self) -> list[dict]:
        """Returns indexed filenames and their chunk counts."""
        counts = Counter(c.get("filename", "unknown") for c in self.chunks)
        return [{"filename": fname, "chunk_count": count} for fname, count in counts.items()]

    def save(self) -> None:
        """Persists the index to disk, or removes old index files if the store is empty."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        paths = self._paths

        if not self.chunks or self.tfidf_matrix is None or self.semantic_matrix is None:
            for path in paths.values():
                path.unlink(missing_ok=True)
            return

        with paths["chunks"].open("w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)

        self.tfidf.save(str(paths["vocab"]))
        np.save(paths["tfidf"], self.tfidf_matrix)
        np.save(paths["semantic"], self.semantic_matrix)

    def load(self) -> bool:
        """Reloads a previously saved index from disk."""
        paths = self._paths
        if not all(p.exists() for p in paths.values()):
            return False

        with paths["chunks"].open("r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        # Backfill filename for any legacy single-document chunks.json
        for c in self.chunks:
            c.setdefault("filename", c.get("source", "legacy_document"))

        self.tfidf = TFIDFEmbedder()
        loaded_tfidf = self.tfidf.load(str(paths["vocab"]))
        if loaded_tfidf is not None:
            self.tfidf = loaded_tfidf

        self.tfidf_matrix = np.load(paths["tfidf"])
        self.semantic_matrix = np.load(paths["semantic"])
        return True

    def search(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "hybrid",
        alpha: float = 0.6,
        filename: str | None = None,
    ) -> list[dict]:
        """
        Searches all documents (or one specific `filename`) and returns the top_k chunks.
        """
        if not self.chunks or self.tfidf_matrix is None or self.semantic_matrix is None:
            raise RuntimeError("Index is empty. Upload a document first.")

        mode = mode.lower()
        if mode not in {"tfidf", "semantic", "hybrid"}:
            raise ValueError("mode must be 'tfidf', 'semantic', or 'hybrid'.")

        if filename and filename != "all":
            valid_indices = [i for i, c in enumerate(self.chunks) if c.get("filename") == filename]
            if not valid_indices:
                raise ValueError(f"Document '{filename}' not found in index.")
            tfidf_mat = self.tfidf_matrix[valid_indices]
            sem_mat = self.semantic_matrix[valid_indices]
        else:
            valid_indices = list(range(len(self.chunks)))
            tfidf_mat = self.tfidf_matrix
            sem_mat = self.semantic_matrix

        if mode == "tfidf":
            scores = tfidf_mat @ self.tfidf.embed_query(query)
        elif mode == "semantic":
            scores = sem_mat @ self.semantic.embed_query(query)
        else:
            tfidf_scores = tfidf_mat @ self.tfidf.embed_query(query)
            sem_scores = sem_mat @ self.semantic.embed_query(query)
            scores = (alpha * sem_scores) + ((1.0 - alpha) * tfidf_scores)

        k = min(top_k, len(valid_indices))
        top_local_indices = np.argsort(scores)[::-1][:k]

        results = []
        for local_idx in top_local_indices:
            global_idx = valid_indices[int(local_idx)]
            chunk = dict(self.chunks[global_idx])
            chunk["score"] = round(float(scores[int(local_idx)]), 4)
            results.append(chunk)

        return results


if __name__ == "__main__":
    chunks_path = Path("index") / "chunks.json"
    if not chunks_path.exists():
        print("Upload a document via the webpage first to generate index/chunks.json.")
    else:
        with chunks_path.open("r", encoding="utf-8") as f:
            sample_chunks = json.load(f)

        # Group existing chunks by filename so multi-doc add_document() can be tested
        grouped: dict[str, list[dict]] = {}
        for chunk in sample_chunks:
            fname = chunk.get("filename", "sample_doc.txt")
            grouped.setdefault(fname, []).append(chunk)

        store = VectorStore(index_dir="index")
        for fname, doc_chunks in grouped.items():
            store.add_document(doc_chunks, filename=fname)
        store.save()
        print("Indexed documents:", store.list_documents(), "\n")

        # Reload from disk to verify persistence
        reloaded = VectorStore(index_dir="index")
        assert reloaded.load(), "Failed to reload index from disk."

        test_query = "chunking overlap"
        for search_mode in ("tfidf", "semantic", "hybrid"):
            hits = reloaded.search(test_query, top_k=2, mode=search_mode)
            print(f"--- Mode: {search_mode.upper()} ---")
            for h in hits:
                print(f"  {h['chunk_id']} (score: {h['score']}) -> {h['text'][:80]}...")
            print()