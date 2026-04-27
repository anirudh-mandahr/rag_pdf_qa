"""Retriever over the pgvector-backed PDF chunk store.

Search modes
------------
**Pure similarity** ranks chunks by embedding proximity to the query and returns
the top‑k nearest neighbors. That is ideal when each hit adds distinct facts.

**MMR (Maximal Marginal Relevance)** still starts from near neighbors but
**penalizes redundancy**: once a highly relevant chunk is chosen, chunks that
are very similar to it (even if also on-topic) are down-ranked. Use MMR when
the top similarity hits are **near-duplicates** (e.g. repeated boilerplate or
multiple chunks from the same PDF page) and you want **diverse** context in the
same k slots.

Scores (cosine distance)
------------------------
This project configures the vector store with **cosine** distance. The score
returned by ``similarity_search_with_score`` is a **distance**, not a
probability:

- **0** means most similar (identical direction for L2-normalized embeddings).
- **Larger values** mean **less** similar.

**Cosine similarity** (often in ``[-1, 1]`` or ``[0, 1]`` depending on
normalization) is related by **similarity ≈ 1 − distance** for the usual
unit-vector cosine distance setup—so a *distance* of 0.2 corresponds to a
*similarity* of about 0.8. UI labels like “confidence” should treat distance as
“how far away” in embedding space, not a calibrated probability.

Why k=4 by default
--------------------
**k** is the number of chunks injected into the prompt. A small k (e.g. 4) is a
practical default: enough passages to cover the answer in many cases without
blowing the **token budget** or diluting the context with marginally relevant
text. Raise k when answers need evidence from many places; lower it for very
short prompts or narrow questions.

Bi-encoder vs cross-encoder reranking
-------------------------------------
The **bi-encoder** (e.g. MiniLM) embeds the query and each chunk **independently**,
so scoring is fast but can miss fine-grained relevance for factual questions.
A **cross-encoder** scores each **(query, chunk)** pair **jointly**—slower but
more accurate. The usual production pattern is **retrieve broadly** with the
bi-encoder (e.g. ``fetch_k=20``--100) then **rerank narrowly** with a
cross-encoder (top ``k=3``--10). :func:`retrieve_with_rerank` uses
``k_initial=20`` by default as a balance between quality and latency; returned
scores are **relevance** scores (**higher** = more relevant), not cosine distance.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from sentence_transformers import CrossEncoder

from .vectorstore import get_vectorstore

DEFAULT_COLLECTION = "pdf_chunks"

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    """Lazy singleton cross-encoder for reranking (loads on first call only)."""

    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


@lru_cache(maxsize=32)
def _get_retriever_cached(
    k: int,
    search_type: str,
    collection_name: str,
) -> BaseRetriever:
    """One retriever instance per (k, mode, collection); built on first use."""

    store = get_vectorstore(collection_name)
    if search_type == "similarity":
        return store.as_retriever(search_type="similarity", search_kwargs={"k": k})
    if search_type == "mmr":
        return store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": 20,
                "lambda_mult": 0.5,
            },
        )
    raise ValueError(
        f"search_type must be 'similarity' or 'mmr', got {search_type!r}"
    )


def get_retriever(
    k: int = 4,
    search_type: str = "similarity",
    *,
    collection_name: str = DEFAULT_COLLECTION,
) -> BaseRetriever:
    """Build a LangChain retriever over ``collection_name``.

    Cached per ``(k, search_type, collection_name)`` so repeated calls are cheap
    and the underlying ``PGVector`` / embedding model are not rebuilt every time.

    Parameters
    ----------
    k
        Number of documents to return per query.
    search_type
        ``"similarity"`` (default) or ``"mmr"``. For ``"mmr"``, ``fetch_k=20``
        and ``lambda_mult=0.5`` are applied (see module docstring).
    collection_name
        PGVector collection (logical name), default ``pdf_chunks``.
    """

    mode = search_type.lower()
    if mode not in ("similarity", "mmr"):
        raise ValueError(
            f"search_type must be 'similarity' or 'mmr', got {search_type!r}"
        )
    return _get_retriever_cached(k, mode, collection_name)


def retrieve_with_scores(
    query: str,
    k: int = 4,
    *,
    collection_name: str = DEFAULT_COLLECTION,
) -> list[tuple[Document, float]]:
    """Run similarity search and return (document, distance) pairs.

    Distances are **cosine distances** from the store configuration (see module
    docstring). Handy for debugging and for showing “how close” each hit is in
    the UI.
    """

    store = get_vectorstore(collection_name)
    return store.similarity_search_with_score(query, k=k)


def retrieve_with_rerank(
    query: str,
    k_initial: int = 20,
    k_final: int = 4,
    *,
    collection_name: str = DEFAULT_COLLECTION,
) -> list[tuple[Document, float]]:
    """Retrieve ``k_initial`` candidates by vector similarity, rerank with a cross-encoder, return top ``k_final``.

    Returns ``(Document, score)`` tuples where ``score`` is the cross-encoder
    relevance score (higher = more relevant), **not** cosine distance.
    """

    store = get_vectorstore(collection_name)
    candidates = store.similarity_search_with_score(query, k=k_initial)
    docs = [d for d, _ in candidates]
    if not docs:
        return []
    pairs = [[query, d.page_content] for d in docs]
    raw_scores = get_reranker().predict(pairs)
    scores = [float(s) for s in raw_scores]
    ranked = sorted(zip(docs, scores, strict=True), key=lambda t: t[1], reverse=True)
    return ranked[:k_final]
