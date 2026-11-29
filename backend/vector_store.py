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