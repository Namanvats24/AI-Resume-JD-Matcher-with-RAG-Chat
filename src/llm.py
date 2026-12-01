"""One place to create the LLM, so every module uses the same settings."""
from langchain_groq import ChatGroq

from src.config import GROQ_MODEL


def get_llm(api_key: str, model: str = GROQ_MODEL, temperature: float = 0.2) -> ChatGroq:
    if not api_key:
        raise ValueError("Groq API key missing. Add GROQ_API_KEY to .env or paste it in the sidebar.")
    return ChatGroq(model=model, temperature=temperature, api_key=api_key)
