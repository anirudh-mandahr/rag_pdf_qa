"""PDF ingestion for a RAG pipeline over PDFs.

Why we chunk:
- **LLM context limits**: we typically can't fit whole PDFs (or many pages) into the prompt.
- **Retrieval precision**: smaller, semantically-coherent pieces let similarity search return
  the most relevant parts instead of an entire page/document.

Why `RecursiveCharacterTextSplitter` (vs `CharacterTextSplitter`):
- It tries to **respect natural text boundaries** (paragraphs > sentences > words) before
  falling back to character-level splitting, which tends to produce cleaner chunks.

Chunk size trade-off:
- **Smaller chunks**: more precise retrieval, but higher chance the answer spans chunks
  (and you may lose surrounding context).
- **Larger chunks**: more context per hit, but retrieval can get noisier and less focused.

Why overlap:
- Important information can sit right at a boundary; overlap reduces the chance it gets
  split across chunks and missed by retrieval or misunderstood by the LLM.
"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_config

logger = logging.getLogger(__name__)


def load_pdfs(pdf_dir: str) -> list[Document]:
    """Load all PDFs from a directory into LangChain Documents (one per page).

    Each page becomes a `Document` with metadata:
    - `source`: filename (not full path)
    - `page`: 1-based page number (int)
    """

    base = Path(pdf_dir).expanduser().resolve()
    if not base.exists() or not base.is_dir():
        raise ValueError(f"pdf_dir must be an existing directory: {pdf_dir!r}")

    pdf_files = sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    pages: list[Document] = []

    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        loaded_pages = loader.load()  # typically one Document per page

        for i, doc in enumerate(loaded_pages):
            # Normalize metadata for traceability across ingestion/retrieval/UX.
            # PyPDFLoader usually provides a 0-based `page` in doc.metadata; we store 1-based.
            page_num = doc.metadata.get("page", i)
            try:
                page_int = int(page_num)
            except (TypeError, ValueError):
                page_int = i

            doc.metadata = {
                "source": pdf_path.name,
                "page": page_int + 1,
            }
            pages.append(doc)

    return pages


def chunk_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    """Split Documents into smaller chunks for embedding + retrieval.

    - Preserves parent metadata.
    - Adds `chunk_index` to each chunk's metadata for traceability.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(docs)

    # Assign a stable chunk index per (source, page) so you can trace answers back.
    counters: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        source = str(chunk.metadata.get("source", ""))
        page = chunk.metadata.get("page")
        try:
            page_int = int(page) if page is not None else -1
        except (TypeError, ValueError):
            page_int = -1

        key = (source, page_int)
        idx = counters.get(key, 0)
        counters[key] = idx + 1

        chunk.metadata = dict(chunk.metadata)
        chunk.metadata["chunk_index"] = idx

    return chunks


def ingest_pipeline(pdf_dir: str) -> list[Document]:
    """Run the ingestion pipeline: load PDFs → chunk pages."""

    cfg = get_config()

    pdf_path = Path(pdf_dir).expanduser().resolve()
    pdf_files = sorted(
        p for p in pdf_path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    ) if pdf_path.exists() and pdf_path.is_dir() else []

    pages = load_pdfs(pdf_dir)
    logger.info("Loaded %d PDFs (%d pages).", len(pdf_files), len(pages))

    chunks = chunk_documents(
        pages, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap
    )
    logger.info("Created %d chunks (chunk_size=%d, overlap=%d).", len(chunks), cfg.chunk_size, cfg.chunk_overlap)

    return chunks
