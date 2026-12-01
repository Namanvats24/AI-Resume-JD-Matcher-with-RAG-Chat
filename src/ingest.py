"""Day 1: load a resume PDF -> split into chunks -> embed -> store in Chroma.

Quick test (run from the project root, not from inside src/):
    python -m src.ingest data/resume.pdf
"""
from functools import lru_cache
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the embedding model once (first run downloads it, ~90 MB)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def load_resume(pdf_path: str):
    """Read a PDF. One Document per page."""
    docs = PyPDFLoader(pdf_path).load()
    if not "".join(d.page_content for d in docs).strip():
        raise ValueError(
            "No text found in this PDF. It may be a scanned image - "
            "please upload a PDF where you can select the text."
        )
    return docs


def split_documents(docs, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Cut pages into small overlapping chunks and number them (chunk_id)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = i
    return chunks


def build_vectorstore(chunks, embeddings=None, persist_directory: str | None = None):
    """Embed chunks and put them in Chroma.

    persist_directory=None keeps everything in memory, so an uploaded resume is
    never written to disk (good for privacy and for hosted apps).
    """
    embeddings = embeddings or get_embeddings()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"resume_{uuid4().hex}",
        persist_directory=persist_directory,
    )


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/resume.pdf"
    pages = load_resume(path)
    chunks = split_documents(pages)
    print(f"Pages: {len(pages)} | Chunks: {len(chunks)}")

    store = build_vectorstore(chunks)
    for hit in store.similarity_search("Python projects", k=3):
        page = hit.metadata.get("page", 0) + 1
        print(f"\n[chunk {hit.metadata['chunk_id']} | page {page}]")
        print(hit.page_content[:200])
