"""Build the vector store from the source PDFs.

Run this ONCE before starting the app:
    python -m src.ingest

It reads every PDF under data/pdfs/, splits each page into ~500-token chunks
with ~50-token overlap, embeds with sentence-transformers, and persists
to ./chroma_db/.

Each chunk carries metadata (source filename, page number, section snippet)
so the Qual Agent can cite where each claim came from.
"""
from pathlib import Path
import fitz  # pymupdf
import chromadb
from sentence_transformers import SentenceTransformer
import re

PDF_DIR = Path(__file__).parent.parent / "data" / "pdfs"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "riyad_bank_docs"

# Sentence-transformer model: small, fast, good enough for our scale.
# bge-small-en is another reasonable choice.
EMBED_MODEL = "all-MiniLM-L6-v2"

# Chunk parameters - 500 tokens is roughly 350-400 words. Overlap helps
# avoid splitting an idea right between two chunks.
CHUNK_WORDS = 350
OVERLAP_WORDS = 50


def chunk_text(text: str, chunk_words: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS):
    """Split text into overlapping word-windows. Yields strings."""
    words = text.split()
    if not words:
        return
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_words])
        if chunk.strip():
            yield chunk
        if i + chunk_words >= len(words):
            break
        i += chunk_words - overlap


def extract_pdf_with_pages(pdf_path: Path):
    """Yield (page_number, page_text) pairs. 1-indexed page numbers."""
    doc = fitz.open(str(pdf_path))
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        # Drop pages with almost no text - they're image-only and would
        # just pollute the index. (The OCR script handles those separately.)
        if len(text.strip()) > 100:
            yield page_num, text
    doc.close()


def main():
    if not PDF_DIR.exists():
        print(f"ERROR: {PDF_DIR} does not exist.")
        print("Create it and copy your PDFs there:")
        print(f"  mkdir -p {PDF_DIR}")
        print(f"  cp /path/to/Data\\ Files/**/*.pdf {PDF_DIR}/")
        return

    pdfs = list(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR}. Copy your PDFs there first.")
        return

    print(f"Found {len(pdfs)} PDFs:")
    for p in pdfs:
        print(f"  - {p.name}")

    print(f"\nLoading embedding model ({EMBED_MODEL})...")
    embedder = SentenceTransformer(EMBED_MODEL)

    print(f"Initializing Chroma at {CHROMA_DIR}...")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Wipe and rebuild - simpler than incremental updates
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    all_ids, all_docs, all_metas, all_embs = [], [], [], []
    total_chunks = 0

    for pdf in pdfs:
        print(f"\nProcessing {pdf.name}...")
        n_chunks_this_pdf = 0
        for page_num, text in extract_pdf_with_pages(pdf):
            for chunk_idx, chunk in enumerate(chunk_text(text)):
                chunk_id = f"{pdf.stem}__p{page_num}__c{chunk_idx}"
                all_ids.append(chunk_id)
                all_docs.append(chunk)
                all_metas.append(
                    {
                        "source": pdf.name,
                        "page": page_num,
                        "chunk_index": chunk_idx,
                    }
                )
                n_chunks_this_pdf += 1
        print(f"  -> {n_chunks_this_pdf} chunks")
        total_chunks += n_chunks_this_pdf

    if not all_docs:
        print("No text extracted. Check that your PDFs have text layers.")
        return

    print(f"\nEmbedding {total_chunks} chunks (this takes a minute)...")
    embeddings = embedder.encode(all_docs, show_progress_bar=True, batch_size=32)

    print("Adding to Chroma in batches...")
    BATCH = 500
    for i in range(0, len(all_ids), BATCH):
        collection.add(
            ids=all_ids[i : i + BATCH],
            documents=all_docs[i : i + BATCH],
            metadatas=all_metas[i : i + BATCH],
            embeddings=embeddings[i : i + BATCH].tolist(),
        )

    print(f"\nDone. Indexed {total_chunks} chunks across {len(pdfs)} PDFs.")
    print(f"Vector store at: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
