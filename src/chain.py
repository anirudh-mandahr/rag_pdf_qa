"""RAG chain wiring (retrieval + LLM) via LangChain Expression Language (LCEL).

What is LCEL?
-------------
**LCEL** (LangChain Expression Language) expresses pipelines as **composed
``Runnable`` objects**: retrieval, prompts, models, and parsers are chained
with the ``|`` operator and can be batched, streamed, or run async with the
same API. Compared to older **``LLMChain``**-style classes, LCEL tends to be
**more composable** (swap retriever or LLM without subclassing), **streaming
friendly** (token streams propagate through the graph), and **async-native**
(``ainvoke`` / ``astream`` without duplicate glue code).

The ``|`` operator
------------------
``a | b`` means “run ``a``, pass its output into ``b``”—like a Unix pipe.
``RunnableParallel`` runs branches on the **same** input and merges outputs
into a dict, which is how we feed both ``context`` and ``question`` into
``ChatPromptTemplate``.

Retrieval and embeddings are **lazy**: :func:`build_rag_chain` only wires
``RunnableLambda`` steps; the retriever, embedding model, and Groq client are
not created until the first ``invoke`` / ``stream``, not when the chain object
is built.

Temperature for RAG
-------------------
We use **``temperature=0``** so the chat model stays close to the **most likely**
continuation: answers should **track the retrieved context** faithfully instead
of sampling creative or speculative phrasing. For grounded QA, lower
temperature reduces gratuitous hallucination (it does not replace good
retrieval or citations).
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel
from langchain_groq import ChatGroq

from .config import get_config
from .prompts import format_docs, rag_chat_prompt
from .retriever import DEFAULT_COLLECTION, get_retriever, retrieve_with_rerank, retrieve_with_scores


def _with_invoke_defaults(x: dict) -> dict:
    """Ensure ``retrieval_k`` and ``collection_name`` are set for downstream steps."""

    cfg = get_config()
    return {
        "question": x["question"],
        "retrieval_k": int(x.get("retrieval_k", cfg.retrieval_k)),
        "collection_name": x.get("collection_name", DEFAULT_COLLECTION),
    }


def _retrieve_documents(x: dict) -> list[Document]:
    """Fetch chunks for ``x[\"question\"]`` (lazy: runs only when the chain executes)."""

    k = int(x["retrieval_k"])
    coll = str(x["collection_name"])
    return get_retriever(k=k, collection_name=coll).invoke(x["question"])


def _prepare_rag_with_scores(x: dict) -> dict:
    """Retrieve chunks, format context; set ``distances`` or ``rerank_scores`` (mutually exclusive)."""

    q = x["question"]
    k = int(x["retrieval_k"])
    coll = str(x["collection_name"])
    use_reranker = bool(x["use_reranker"])

    if use_reranker:
        pairs = retrieve_with_rerank(
            q, k_initial=20, k_final=k, collection_name=coll
        )
        docs = [d for d, _ in pairs]
        rerank_scores = [s for _, s in pairs]
        return {
            "question": q,
            "retrieval_k": k,
            "collection_name": coll,
            "use_reranker": use_reranker,
            "sources": docs,
            "distances": None,
            "rerank_scores": rerank_scores,
            "context": format_docs(docs),
        }

    pairs = retrieve_with_scores(q, k=k, collection_name=coll)
    docs = [d for d, _ in pairs]
    distances = [s for _, s in pairs]
    return {
        "question": q,
        "retrieval_k": k,
        "collection_name": coll,
        "use_reranker": use_reranker,
        "sources": docs,
        "distances": distances,
        "rerank_scores": None,
        "context": format_docs(docs),
    }


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """Groq chat model for answer generation (deterministic, retrieval-grounded)."""

    cfg = get_config()
    return ChatGroq(
        model=cfg.llm_model,
        temperature=0,
        api_key=cfg.groq_api_key,
    )


def _llm_invoke(messages: object) -> object:
    """Run the chat model (lazy: ``get_llm()`` on first chain step that needs it)."""

    return get_llm().invoke(messages)


def build_rag_chain() -> Runnable:
    """Return a chain ``{"question": str} -> str``.

    Optional invoke keys: ``retrieval_k`` (int), ``collection_name`` (str); defaults
    come from config / :data:`retriever.DEFAULT_COLLECTION`.

    Composes: retrieve → ``format_docs`` → prompt → LLM → string parser, using
    ``RunnableParallel`` so ``context`` and ``question`` reach the template.
    Does not call the retriever or load embeddings until ``invoke``/``stream``.
    """

    normalized = RunnableLambda(_with_invoke_defaults)
    retrieve_docs = RunnableLambda(_retrieve_documents)
    question = RunnableLambda(lambda x: x["question"])

    return (
        normalized
        | RunnableParallel(
            context=retrieve_docs | RunnableLambda(format_docs),
            question=question,
        )
        | rag_chat_prompt
        | RunnableLambda(_llm_invoke)
        | StrOutputParser()
    )


def build_rag_chain_with_sources(*, use_reranker: bool = True) -> Runnable:
    """Return a chain ``invoke -> {"answer", "sources", "distances", "rerank_scores"}``.

    Input: at least ``{"question": str}``; optional ``retrieval_k``,
    ``collection_name``, ``use_reranker`` (defaults to the ``use_reranker``
    argument here if omitted).

    When ``use_reranker`` is True: ``rerank_scores`` lists cross-encoder
    relevance (**higher** = better); ``distances`` is None.

    When False: ``distances`` lists cosine distances from the vector store
    (**lower** = more similar); ``rerank_scores`` is None.

    ``sources`` aligns index-wise with whichever score list is non-None.
    """

    def _defaults_with_rerank(x: dict) -> dict:
        d = _with_invoke_defaults(x)
        d["use_reranker"] = bool(x.get("use_reranker", use_reranker))
        return d

    prepared = RunnableLambda(_defaults_with_rerank) | RunnableLambda(
        _prepare_rag_with_scores
    )

    answer_chain = (
        RunnableLambda(lambda x: {"context": x["context"], "question": x["question"]})
        | rag_chat_prompt
        | RunnableLambda(_llm_invoke)
        | StrOutputParser()
    )

    return prepared | RunnableParallel(
        answer=answer_chain,
        sources=RunnableLambda(lambda x: x["sources"]),
        distances=RunnableLambda(lambda x: x["distances"]),
        rerank_scores=RunnableLambda(lambda x: x["rerank_scores"]),
    )
