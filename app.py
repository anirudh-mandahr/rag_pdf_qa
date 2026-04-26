"""Streamlit chat UI for PDF RAG Q&A."""

from __future__ import annotations

import streamlit as st

from src.chain import build_rag_chain_with_sources
from src.config import ConfigError, get_config
from src.retriever import DEFAULT_COLLECTION

SNIPPET_LEN = 380


@st.cache_resource
def get_rag_chain():
    """Reuse one compiled chain; retrieval ``k`` / collection are passed at ``invoke``."""

    return build_rag_chain_with_sources()


def _snippet(text: str, max_len: int = SNIPPET_LEN) -> str:
    t = text.strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 1].rstrip() + "…"


def _render_sources(source_blocks: list[dict]) -> None:
    with st.expander("📄 Sources"):
        for i, block in enumerate(source_blocks):
            fn = block["filename"]
            pg = block["page"]
            dist = block.get("distance")
            lines = [f"**{fn}** — page {pg}"]
            if dist is not None:
                lines.append(
                    f"Cosine distance: `{float(dist):.4f}` _(lower = more similar)_"
                )
            st.markdown("\n\n".join(lines))
            st.caption(block["snippet"])
            if i < len(source_blocks) - 1:
                st.divider()


def main() -> None:
    st.set_page_config(page_title="PDF RAG QA", page_icon="📚", layout="wide")

    try:
        cfg = get_config()
    except ConfigError as e:
        st.error(str(e))
        st.stop()

    st.title("📚 PDF RAG Q&A")
    st.markdown(
        "Ask questions about ingested PDFs. Answers are grounded in retrieved chunks "
        "and should include source citations."
    )
    st.divider()

    with st.sidebar:
        st.subheader("Settings")
        collection_name = st.text_input("Collection name", value=DEFAULT_COLLECTION)
        st.caption("Embedding model")
        st.code(cfg.embedding_model, language=None)
        st.caption("LLM")
        st.code(cfg.llm_model, language=None)
        st.divider()
        default_k = min(max(cfg.retrieval_k, 1), 10)
        retrieval_k = st.slider("Chunks to retrieve (k)", 1, 10, default_k)
        st.divider()
        if st.button("Clear chat"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    chain = get_rag_chain()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("source_blocks"):
                _render_sources(msg["source_blocks"])

    if prompt := st.chat_input("Ask a question about your PDFs…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🔍 Retrieving and generating…"):
                try:
                    out = chain.invoke(
                        {
                            "question": prompt,
                            "retrieval_k": retrieval_k,
                            "collection_name": collection_name.strip() or DEFAULT_COLLECTION,
                        }
                    )
                except Exception as e:
                    st.error(f"Request failed: {e}")
                    st.stop()

            answer = out["answer"]
            st.markdown(answer)

            sources = out.get("sources") or []
            distances = out.get("distances") or []
            source_blocks: list[dict] = []
            for i, doc in enumerate(sources):
                dist = distances[i] if i < len(distances) else None
                if dist is not None:
                    try:
                        dist = float(dist)
                    except (TypeError, ValueError):
                        dist = None
                source_blocks.append(
                    {
                        "filename": doc.metadata.get("source", "unknown"),
                        "page": doc.metadata.get("page", "?"),
                        "distance": dist,
                        "snippet": _snippet(doc.page_content),
                    }
                )

            if source_blocks:
                _render_sources(source_blocks)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "source_blocks": source_blocks,
                }
            )


if __name__ == "__main__":
    main()
