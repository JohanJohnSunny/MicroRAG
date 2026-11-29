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