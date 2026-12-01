"""Day 2: semantic match score between a resume and a job description.

Idea: embed every resume chunk and every JD chunk. For each JD chunk, find the
most similar resume chunk. Average those best similarities -> match score.
(We do it chunk-by-chunk because small embedding models only read ~256 tokens,
so embedding a whole resume in one go would silently cut it off.)
"""
from dataclasses import dataclass

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import SEMANTIC_WEIGHT, SIM_HIGH, SIM_LOW


@dataclass
class ScoreResult:
    score: float             # 0-100 (calibrated)
    raw_similarity: float    # average best cosine similarity (0-1)
    weakest: list[dict]      # JD parts the resume covers least


def split_jd(jd_text: str, chunk_size: int = 300, chunk_overlap: int = 30) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(jd_text) if c.strip()]


def scale_similarity(raw: float, low: float = SIM_LOW, high: float = SIM_HIGH) -> float:
    """Map raw cosine similarity (~0.2-0.6) onto a friendlier 0-100 scale."""
    return float(np.clip((raw - low) / (high - low), 0.0, 1.0) * 100)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def semantic_score(embeddings, resume_chunks: list[str], jd_chunks: list[str], n_weakest: int = 3) -> ScoreResult:
    if not resume_chunks or not jd_chunks:
        raise ValueError("Both the resume and the job description need some text.")

    resume_vecs = _normalize(np.array(embeddings.embed_documents(resume_chunks)))
    jd_vecs = _normalize(np.array(embeddings.embed_documents(jd_chunks)))

    sims = jd_vecs @ resume_vecs.T          # rows = JD chunks, cols = resume chunks
    best_sim = sims.max(axis=1)             # best resume match for each JD chunk
    best_idx = sims.argmax(axis=1)
    raw = float(best_sim.mean())

    weakest = [
        {
            "jd_text": jd_chunks[i],
            "similarity": float(best_sim[i]),
            "closest_resume_text": resume_chunks[best_idx[i]],
        }
        for i in np.argsort(best_sim)[:n_weakest]
    ]
    return ScoreResult(score=scale_similarity(raw), raw_similarity=raw, weakest=weakest)


def keyword_coverage(matched: list[str], missing: list[str]) -> float:
    """Percent of the JD's skills that the resume already contains."""
    total = len(matched) + len(missing)
    return 100.0 * len(matched) / total if total else 0.0


def overall_score(semantic: float, coverage: float, w_semantic: float = SEMANTIC_WEIGHT) -> float:
    return w_semantic * semantic + (1 - w_semantic) * coverage
