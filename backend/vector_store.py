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
    
