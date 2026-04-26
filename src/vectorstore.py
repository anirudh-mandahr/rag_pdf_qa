"""Postgres + pgvector storage for PDF chunk embeddings (LangChain `PGVector`).

What is pgvector?
-----------------
`pgvector` is a PostgreSQL extension that adds a native `vector` type and
similarity search operators/indexes. LangChain's `PGVector` (from
`langchain_postgres`) stores document text, embeddings, and metadata in
Postgres tables instead of a separate vector database.

Why Postgres + pgvector instead of a dedicated vector DB?
---------------------------------------------------------
- **Operational simplicity**: one database for app data, auth, and vectors.
- **ACID transactions**: ingest and metadata updates stay consistent with the rest
  of your stack.
- **Relational joins & filters**: combine vector search with SQL filters
  (tenant IDs, document ACLs, time ranges) in one query path.

Cosine vs L2 vs inner product
-----------------------------
Embeddings are high-dimensional vectors. "Similarity search" picks neighbors
in that space; the **distance metric** must match how your embedding model was
trained and normalized.

- **Cosine distance** (what we use here): compares **direction** of vectors,
  ignoring magnitude. Natural for **L2-normalized** sentence embeddings (common
  in models like MiniLM) where scale is less meaningful than orientation.
- **L2 (Euclidean) distance**: compares **geometric distance** in the full
  vector space. Good when magnitude carries signal or you are not normalizing.
- **Inner product (dot product)**: related to cosine when vectors are normalized;
  often used for maximum-inner-product search in some ANN setups.

If the metric does not match the embedding geometry, rankings can look
"wrong" even when retrieval sort-of works.

HNSW index
----------
See :func:`create_hnsw_index` for creating an HNSW index on
``langchain_pg_embedding`` after ingest. ``langchain_postgres`` benefits from a
stable embedding dimension when building vector indexes.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy

import psycopg

from .config import get_config

logger = logging.getLogger(__name__)

# LangChain may build one huge INSERT for all rows; large PDFs → thousands of floats
# per statement and can exceed managed Postgres / pooler max packet or query size.
_DEFAULT_UPSERT_BATCH_SIZE = 32

_ALTER_EMBEDDING_DIMENSION_TMPL = """
ALTER TABLE langchain_pg_embedding
  ALTER COLUMN embedding TYPE vector({dim})
  USING embedding::vector({dim});
""".strip()

_HNSW_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS langchain_pg_embedding_hnsw_idx
ON langchain_pg_embedding
USING hnsw (embedding vector_cosine_ops);
""".strip()


def _database_url_for_psycopg(database_url: str) -> str:
    """Turn a SQLAlchemy-style URI into one ``psycopg.connect`` accepts."""

    if database_url.startswith("postgresql+psycopg://"):
        return "postgresql://" + database_url.removeprefix("postgresql+psycopg://")
    return database_url


def create_hnsw_index() -> None:
    """Create an HNSW index on ``langchain_pg_embedding.embedding`` (cosine).

    **HNSW** (Hierarchical Navigable Small World) is a **graph-based approximate
    nearest neighbor (ANN)** method: points in vector space are linked into a
    navigable graph so a query can “walk” toward close neighbors instead of
    comparing against every row.

    **Why we need an index:** Without it, each similarity query tends toward
    **O(n)** table scans—fine for hundreds of vectors, acceptable for modest
    corpora, but **slow at millions**. HNSW targets **sublinear** query latency
    for ANN search in pgvector.

    **Why ``vector_cosine_ops``:** pgvector indexes are tied to an **operator
    class** that must match how you compare vectors. This project uses **cosine
    distance** in :func:`get_vectorstore` (``DistanceStrategy.COSINE``).
    ``vector_cosine_ops`` indexes the cosine-distance operators so the planner
    can use this index for the same metric LangChain issues in SQL.

    **Tradeoffs:** HNSW uses **more memory** (the graph structure), **build
    time** can be noticeable on large tables, and retrieval is **approximate**
    (small recall loss versus exact brute force). For interactive RAG, the speed
    gain usually outweighs these costs.

    **Dimension:** pgvector HNSW requires ``embedding`` to be ``vector(n)``, not
    an untyped ``vector``. LangChain may have created a dimensionless column; this
    routine runs ``ALTER COLUMN ... TYPE vector(n)`` first using
    ``EMBEDDING_DIMENSIONS`` from config (default **384** for MiniLM).

    Executes raw DDL via **psycopg** (``autocommit``) so it is not blocked by an
    idle transaction on the same connection pool as the app.
    """

    cfg = get_config()
    dim = cfg.embedding_dimensions
    conninfo = _database_url_for_psycopg(cfg.database_url)
    alter_sql = _ALTER_EMBEDDING_DIMENSION_TMPL.format(dim=dim)
    with psycopg.connect(conninfo, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(alter_sql)
            cur.execute(_HNSW_INDEX_SQL)
    logger.info(
        "Set embedding column to vector(%d) and ensured HNSW index on langchain_pg_embedding.",
        dim,
    )

# Lazy singleton: no Hugging Face / sentence-transformers download until first use.
_embeddings: Embeddings | None = None


def get_embeddings() -> Embeddings:
    """Return a cached HuggingFace embedding model.

    The model is loaded on the **first** call to this function (not at import
    time). Subsequent calls reuse the same instance. ``get_vectorstore()`` calls
    this when the store is first created.
    """

    global _embeddings
    if _embeddings is None:
        cfg = get_config()
        _embeddings = HuggingFaceEmbeddings(model_name=cfg.embedding_model)
    return _embeddings


def get_vectorstore(collection_name: str = "pdf_chunks") -> PGVector:
    """Return a `PGVector` store for the given logical collection name.

    Uses **cosine** distance for similarity (see module docstring). Metadata is
    stored as **JSONB** (`use_jsonb=True`) for efficient querying/GiN-style use
    as supported by the integration.
    """

    cfg = get_config()
    return _get_vectorstore_cached(collection_name, cfg.embedding_dimensions)


@lru_cache(maxsize=32)
def _get_vectorstore_cached(collection_name: str, embedding_length: int) -> PGVector:
    cfg = get_config()
    return PGVector(
        embeddings=get_embeddings(),
        connection=cfg.database_url,
        collection_name=collection_name,
        embedding_length=embedding_length,
        distance_strategy=DistanceStrategy.COSINE,
        use_jsonb=True,
    )


def add_documents(
    docs: list[Document],
    collection_name: str = "pdf_chunks",
    *,
    batch_size: int | None = None,
) -> None:
    """Embed and persist documents into the vector store.

    Documents are upserted in batches (default: ``_DEFAULT_UPSERT_BATCH_SIZE``) so
    each SQL statement stays small enough for hosts like Supabase that limit
    request/query size.
    """

    if not docs:
        logger.info("No documents to add (collection=%r).", collection_name)
        return

    chunk = batch_size if batch_size is not None else _DEFAULT_UPSERT_BATCH_SIZE
    if chunk < 1:
        raise ValueError("batch_size must be >= 1")

    store = get_vectorstore(collection_name)
    n = len(docs)
    for start in range(0, n, chunk):
        store.add_documents(docs[start : start + chunk])
    logger.info(
        "Added %d document(s) to vector collection %r (batch_size=%d).",
        n,
        collection_name,
        chunk,
    )


def clear_collection(collection_name: str = "pdf_chunks") -> None:
    """Remove all vectors for a collection and recreate an empty collection.

    Useful during development when re-ingesting PDFs: deletes the collection row
    (embeddings cascade) then creates a fresh collection with the same name.
    """

    store = get_vectorstore(collection_name)
    store.delete_collection()
    store.create_collection()
    logger.info("Cleared and recreated vector collection %r.", collection_name)
