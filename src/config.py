"""Central settings. Change numbers here, not all over the code."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Embeddings / chunking (Day 1) ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500      # characters per resume chunk
CHUNK_OVERLAP = 50    # characters repeated between neighbouring chunks

# --- LLM (Groq) ---
# llama-3.3-70b-versatile was retired by Groq (Aug 2026). If this model is ever
# retired too, set GROQ_MODEL in .env to one listed at console.groq.com/docs/models
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# --- Retrieval ---
TOP_K = 4              # chunks used to answer a chat question
SUGGESTION_TOP_K = 8   # chunks shown to the suggestion step

# --- Score calibration (Day 2) ---
# MiniLM cosine similarity between related texts is usually ~0.2-0.6, so we
# stretch that range onto 0-100. These two numbers are a heuristic, tune them.
SIM_LOW = 0.20
SIM_HIGH = 0.60
SEMANTIC_WEIGHT = 0.6  # overall = 0.6 * semantic + 0.4 * keyword coverage
