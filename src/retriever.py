"""Fully local retrieval for the Qual Agent.

``src.ingest`` still demonstrates the Chroma/embedding vector-store pipeline
required by the case. For the live Streamlit path, this module avoids model
downloads and Chroma telemetry by reading the provided PDFs directly, chunking
them in memory once, and ranking chunks with lexical overlap.
"""
from pathlib import Path
from functools import lru_cache
import math
import re

PDF_DIR = Path(__file__).parent.parent / "data" / "pdfs"
CHUNK_WORDS = 350
OVERLAP_WORDS = 50

_corpus = None

_STOPWORDS = {
    "about",
    "across",
    "and",
    "are",
    "bank",
    "did",
    "does",
    "for",
    "from",
    "had",
    "has",
    "how",
    "in",
    "into",
    "its",
    "list",
    "main",
    "make",
    "name",
    "names",
    "of",
    "riyad",
    "riyadh",
    "show",
    "table",
    "the",
    "to",
    "was",
    "were",
    "what",
    "which",
    "who",
    "with",
    "year",
}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", text.lower())
    return {word.strip("-") for word in words if word not in _STOPWORDS}


def _chunk_text(text: str):
    words = text.split()
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + CHUNK_WORDS]).strip()
        if chunk:
            yield chunk
        if i + CHUNK_WORDS >= len(words):
            break
        i += CHUNK_WORDS - OVERLAP_WORDS


def _ensure_loaded():
    global _corpus
    if _corpus is not None:
        return
    if not PDF_DIR.exists():
        raise RuntimeError(f"PDF directory not found at {PDF_DIR}.")

    import fitz

    corpus = []
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
        doc = fitz.open(str(pdf_path))
        try:
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text()
                if len(text.strip()) <= 100:
                    continue
                for chunk in _chunk_text(text):
                    corpus.append(
                        {
                            "text": chunk,
                            "source": pdf_path.name,
                            "page": page_num,
                            "tokens": _tokens(chunk),
                        }
                    )
        finally:
            doc.close()

    if not corpus:
        raise RuntimeError(f"No readable PDF text found under {PDF_DIR}.")
    _corpus = corpus


@lru_cache(maxsize=128)
def retrieve(query: str, k: int = 5) -> list[dict]:
    """Retrieve top-k local PDF chunks for a query."""
    _ensure_loaded()
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    scored = []
    for item in _corpus:
        overlap = query_tokens & item["tokens"]
        if not overlap:
            continue
        precision = len(overlap) / math.sqrt(max(len(item["tokens"]), 1))
        recall = len(overlap) / len(query_tokens)
        score = 0.65 * recall + 0.35 * precision
        scored.append((score, item))

    scored.sort(key=lambda row: row[0], reverse=True)
    return [
        {
            "text": item["text"],
            "source": item["source"],
            "page": item["page"],
            "similarity": round(float(score), 3),
        }
        for score, item in scored[:k]
    ]
