"""RAG prompt templates for chat models.

Uses ``ChatPromptTemplate`` so chains can pass ``context`` and ``question``
after retrieval. Use :func:`format_docs` to turn ``Document`` list into the
string bound to ``context``.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

RAG_SYSTEM_PROMPT = """You are a helpful assistant answering questions using **only** the context provided below.

Rules:
- Base every factual claim on the context. Do not invent facts or use outside knowledge.
- If the context does not contain enough information to answer, reply exactly with: I don't have enough information in the provided documents to answer that
- When you use information from the context, cite it inline using this form: [Source: filename, page X] (match the filename and page from the context headers).
- Be concise, but give a complete answer that fully addresses the question when the context supports it."""

RAG_USER_PROMPT = """Use the following context to answer the question.

{context}

Question: {question}"""

rag_chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", RAG_USER_PROMPT),
    ]
)


def format_docs(docs: list[Document]) -> str:
    """Format retrieved chunks for the prompt: header + body + ``---`` delimiter."""

    blocks: list[str] = []
    for doc in docs:
        filename = doc.metadata.get("source") or "unknown"
        page = doc.metadata.get("page", "?")
        blocks.append(
            f"[Source: {filename}, page {page}]\n{doc.page_content}\n---"
        )
    return "\n\n".join(blocks)
