import json
import os
import numpy as np

from backend.embedder import TFIDFEmbedder, SemanticEmbedder

class VectorStore:
    """
    A custom, pure-NumPy vector store that holds both TF-IDF and Semantic
    embeddings, persists them to disk, and supports keyword, semantic,
    and hybrid search.
    """

    def __init__(self, index_dir: str = "index"):
        self.index_dir = index_dir
        self.chunks: list[dict] = []
        self.tfidf = TFIDFEmbedder()
        self.semantic = SemanticEmbedder()
        self.tfidf_matrix: np.ndarray | None = None
        self.semantic_matrix: np.ndarray | None = None
    
    def build_index(self, chunks: list[dict]) -> None:
        """
        Takes the chunk dictionaries from ingest.py and generates both
        TF-IDF and semantic vector matrices in memory.
        """
        if not chunks:
            raise ValueError("Cannot build an index from an empty list of chunks.")

        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        # Reset and fit TF-IDF fresh on the new document's chunks
        self.tfidf = TFIDFEmbedder()
        self.tfidf_matrix = self.tfidf.embed_documents(texts)

        # Generate dense 384-dim semantic vectors
        self.semantic_matrix = self.semantic.embed_documents(texts)
    
    def save(self) -> None:
        """
        Saves chunks, TF-IDF vocabulary, and both NumPy vector matrices to disk
        so the server can reload them without re-embedding.
        """
        if self.tfidf_matrix is None or self.semantic_matrix is None:
            raise RuntimeError("No index built yet. Call build_index() before save().")

        os.makedirs(self.index_dir, exist_ok=True)

        # 1. Save chunk text & metadata
        with open(os.path.join(self.index_dir, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, indent=2, ensure_ascii=False)

        # 2. Save TF-IDF vocabulary and IDF weights
        self.tfidf.save(os.path.join(self.index_dir, "tfidf_vocab.json"))

        # 3. Save vector matrices as fast binary .npy files
        np.save(os.path.join(self.index_dir, "tfidf_vectors.npy"), self.tfidf_matrix)
        np.save(os.path.join(self.index_dir, "semantic_vectors.npy"), self.semantic_matrix)

    def load(self) -> bool:
        """
        Reloads a previously saved index from disk.
        Returns True if loaded successfully, or False if no saved index exists yet.
        """
        chunks_path = os.path.join(self.index_dir, "chunks.json")
        vocab_path = os.path.join(self.index_dir, "tfidf_vocab.json")
        tfidf_path = os.path.join(self.index_dir, "tfidf_vectors.npy")
        sem_path = os.path.join(self.index_dir, "semantic_vectors.npy")

        if not all(os.path.exists(p) for p in [chunks_path, vocab_path, tfidf_path, sem_path]):
            return False

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        self.tfidf = TFIDFEmbedder().load(vocab_path)
        self.tfidf_matrix = np.load(tfidf_path)
        self.semantic_matrix = np.load(sem_path)
        return True

    def search(self,query: str,top_k: int = 3,mode: str = "hybrid",alpha: float = 0.6,) -> list[dict]:
        """
        Searches the index and returns the top_k most relevant chunks.
        mode: "tfidf" | "semantic" | "hybrid"
        alpha: weight for semantic score in hybrid mode (0.0 to 1.0)
        """
        if not self.chunks or self.tfidf_matrix is None or self.semantic_matrix is None:
            raise RuntimeError("Index is empty. Upload a document or load an existing index first.")

        if mode not in {"tfidf", "semantic", "hybrid"}:
            raise ValueError("mode must be 'tfidf', 'semantic', or 'hybrid'.")

        # Compute similarity scores using matrix-vector dot product (@)
        if mode == "tfidf":
            q_vec = self.tfidf.embed_query(query)
            scores = self.tfidf_matrix @ q_vec

        elif mode == "semantic":
            q_vec = self.semantic.embed_query(query)
            scores = self.semantic_matrix @ q_vec

        else:  # hybrid
            tfidf_scores = self.tfidf_matrix @ self.tfidf.embed_query(query)
            sem_scores = self.semantic_matrix @ self.semantic.embed_query(query)
            scores = (alpha * sem_scores) + ((1.0 - alpha) * tfidf_scores)

        # Clamp top_k so it never exceeds the total number of chunks
        k = min(top_k, len(self.chunks))

        # argsort() sorts ascending; [::-1] reverses to descending; [:k] takes top k
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            chunk = dict(self.chunks[int(idx)])  # Copy so we don't mutate self.chunks
            chunk["score"] = round(float(scores[int(idx)]), 4)
            results.append(chunk)

        return results
    
if __name__ == "__main__":
    chunks_path = os.path.join("index", "chunks.json")
    if not os.path.exists(chunks_path):
        print("Upload a document via the webpage first to generate index/chunks.json.")
    else:
        with open(chunks_path, "r", encoding="utf-8") as f:
            sample_chunks = json.load(f)

        store = VectorStore(index_dir="index")
        store.build_index(sample_chunks)
        store.save()
        print(f"Indexed and saved {len(sample_chunks)} chunks to index/.\n")

        # Reload from disk to verify persistence works
        reloaded = VectorStore(index_dir="index")
        reloaded.load()

        test_query = "chunking overlap"
        for search_mode in ["tfidf", "semantic", "hybrid"]:
            hits = reloaded.search(test_query, top_k=2, mode=search_mode)
            print(f"--- Mode: {search_mode.upper()} ---")
            for h in hits:
                print(f"  {h['chunk_id']} (score: {h['score']}) -> {h['text'][:80]}...")
            print()