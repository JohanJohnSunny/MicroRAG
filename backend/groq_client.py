import os
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"  # Swap to "openai/gpt-oss-120b" for heavier reasoning

class GroqClient:
    """
    Lightweight HTTP client for Groq's OpenAI-compatible Chat Completions API.
    Formats retrieved RAG chunks into a grounded prompt and enforces token limits.
    """

    def __init__(self, model: str = DEFAULT_MODEL):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found. Add it to your .env file.")
        self.model = model

    def _build_context(self, chunks: list[dict], max_chars: int = 6000) -> str:
        """
        Formats retrieved chunks with their IDs and page numbers.
        Caps total context size to stay comfortably under Groq's free-tier TPM limit.
        """
        parts = []
        total_chars = 0

        for chunk in chunks:
            header = f"[{chunk['chunk_id']} | Page {chunk.get('page_number', '?')}]"
            entry = f"{header}\n{chunk['text']}"

            if total_chars + len(entry) > max_chars:
                break

            parts.append(entry)
            total_chars += len(entry)

        return "\n\n---\n\n".join(parts)
    
    def generate_answer(self,query: str,retrieved_chunks: list[dict],temperature: float = 0.2,max_tokens: int = 512) -> str:
        """
        Sends the retrieved context + user question to Groq and returns the answer.
        """
        context = self._build_context(retrieved_chunks)

        system_prompt = (
            "You are a precise assistant for a Retrieval-Augmented Generation (RAG) system. "
            "Answer the user's question using ONLY the provided context chunks. "
            "Cite the chunk IDs (e.g., [chunk_0]) whenever you use information from them. "
            "If the context does not contain the answer, say: "
            "'I could not find the answer in the uploaded document.'"
        )

        user_prompt = f"Context:\n{context}\n\nQuestion:\n{query}"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        response = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)

        if response.status_code != 200:
            raise RuntimeError(f"Groq API error ({response.status_code}): {response.text}")

        data = response.json()
        return data["choices"][0]["message"]["content"].strip()

if __name__ == "__main__":
    from backend.vector_store import VectorStore

    store = VectorStore(index_dir="index")
    if not store.load():
        print("No saved index found. Run 'python -m backend.vector_store' first.")
    else:
        test_query = "What is this document about?"
        top_chunks = store.search(test_query, top_k=3, mode="hybrid")

        client = GroqClient()
        answer = client.generate_answer(test_query, top_chunks)

        print(f"Question: {test_query}\n")
        print(f"Groq Answer:\n{answer}\n")
        print("Chunks used:", [c["chunk_id"] for c in top_chunks])