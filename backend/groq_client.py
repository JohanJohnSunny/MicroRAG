import os
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"  # Swap to "openai/gpt-oss-120b" for heavier reasoning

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