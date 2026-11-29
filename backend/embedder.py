import json
import math
import os
import re
from collections import Counter
import numpy as np


# Minimal stopword list to filter out high-frequency filler words
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "this", "but", "they", "have",
    "had", "what", "when", "where", "who", "which", "why", "how", "or",
}

def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    Normalizes a 1D vector or 2D matrix (row-wise) to unit length (L2 norm = 1).
    Safeguards against division by zero for all-zero vectors.
    """
    if vectors.ndim == 1:
        norm = np.linalg.norm(vectors)
        return vectors / norm if norm > 0 else vectors

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Replace 0 norms with 1 so zero-vectors stay zero instead of becoming NaN
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms

class TFIDFEmbedder:
    """
    Pure-Python + NumPy TF-IDF vectorizer built from scratch.
    Produces L2-normalized dense float32 vectors for fast cosine similarity.
    """

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float32)
        
    def _tokenize(self, text: str) -> list[str]:
        """Lowercases text, extracts alphanumeric tokens, and removes stopwords."""
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]

