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

    def fit(self, texts: list[str]) -> "TFIDFEmbedder":
        """
        Builds the vocabulary and computes smooth IDF weights across all documents:
        IDF(t) = ln((N + 1) / (df(t) + 1)) + 1
        """
        num_docs = len(texts)
        if num_docs == 0:
            raise ValueError("Cannot fit TFIDFEmbedder on an empty list of texts.")

        doc_freq: Counter = Counter()
        for text in texts:
            unique_tokens = set(self._tokenize(text))
            for token in unique_tokens:
                doc_freq[token] += 1

        # Sort vocabulary for deterministic column indices
        sorted_terms = sorted(doc_freq.keys())
        self.vocab = {term: idx for idx, term in enumerate(sorted_terms)}

        idf_values = [
            math.log((num_docs + 1) / (doc_freq[term] + 1)) + 1.0
            for term in sorted_terms
        ]
        self.idf = np.array(idf_values, dtype=np.float32)
        return self

    def _vectorize_single(self, text: str) -> np.ndarray:
        """Converts a single string into an unnormalized TF-IDF vector."""
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        tokens = self._tokenize(text)
        if not tokens:
            return vec

        term_counts = Counter(tokens)
        total_terms = len(tokens)

        for term, count in term_counts.items():
            idx = self.vocab.get(term)
            if idx is not None:
                tf = count / total_terms
                vec[idx] = tf * self.idf[idx]

        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Fits on the corpus (if not already fitted) and returns an L2-normalized (N x V) matrix."""
        if not self.vocab:
            self.fit(texts)

        matrix = np.vstack([self._vectorize_single(t) for t in texts])
        return l2_normalize(matrix)

    def embed_query(self, query: str) -> np.ndarray:
        """Transforms a single query string into an L2-normalized 1D vector of shape (V,)."""
        if not self.vocab:
            raise RuntimeError("TFIDFEmbedder must be fitted or loaded before embedding a query.")

        vec = self._vectorize_single(query)
        return l2_normalize(vec)

    def save(self, path: str) -> None:
        """Persists vocabulary and IDF weights to a JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "vocab": self.vocab,
            "idf": self.idf.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def load(self, path: str) -> "TFIDFEmbedder":
        """Reloads vocabulary and IDF weights from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.vocab = payload["vocab"]
        self.idf = np.array(payload["idf"], dtype=np.float32)
        return self

class SemanticEmbedder:
    """
    Local dense semantic embedder using sentence-transformers (all-MiniLM-L6-v2).
    Produces L2-normalized 384-dimensional float32 vectors.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None  # Lazy-loaded on first use

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot embed an empty list of texts.")

        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        return l2_normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        """Encodes a single query string into an L2-normalized 1D float32 vector of shape (384,)."""
        model = self._load_model()
        vec = model.encode(query, convert_to_numpy=True).astype(np.float32)
        return l2_normalize(vec)


if __name__ == "__main__":
    chunks_path = os.path.join("index", "chunks.json")
    if not os.path.exists(chunks_path):
        print("Upload a document via the webpage first to generate index/chunks.json.")
    else:
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        texts = [c["text"] for c in chunks]

        # 1. Test TF-IDF
        tfidf = TFIDFEmbedder()
        tfidf_matrix = tfidf.embed_documents(texts)
        print(f"TF-IDF Matrix Shape:   {tfidf_matrix.shape}")

        # 2. Test Semantic
        semantic = SemanticEmbedder()
        sem_matrix = semantic.embed_documents(texts)
        print(f"Semantic Matrix Shape: {sem_matrix.shape}")
        print(f"Semantic L2 norm:      {np.linalg.norm(sem_matrix[0]):.4f}")

        # 3. Compare both on the same query
        query_str = " ".join(texts[0].split()[:5])
        tfidf_scores = tfidf_matrix @ tfidf.embed_query(query_str)
        sem_scores = sem_matrix @ semantic.embed_query(query_str)

        print(f"\nTest Query: '{query_str}'")
        print(f"TF-IDF Top Match:   {chunks[int(np.argmax(tfidf_scores))]['chunk_id']} (Score: {tfidf_scores.max():.4f})")
        print(f"Semantic Top Match: {chunks[int(np.argmax(sem_scores))]['chunk_id']} (Score: {sem_scores.max():.4f})")