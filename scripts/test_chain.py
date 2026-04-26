"""Smoke test: cheap import vs first invoke (loads embeddings).

Run from the project root::

    python -m scripts.test_chain

Importing and calling :func:`src.chain.build_rag_chain` should not load the
embedding model; the first ``chain.invoke(...)`` does (and then loads the LLM).
"""

from __future__ import annotations

import sys


def main() -> int:
    print("Importing build_rag_chain (no embedding download expected yet)...")
    from src.chain import build_rag_chain  # deliberate late import

    print("Building chain (still no embedding download expected)...")
    chain = build_rag_chain()

    print("Invoking chain (first run: loads embeddings, hits DB, calls LLM)...")
    answer = chain.invoke(
        {"question": "What is retrieval-augmented generation in one sentence?"}
    )
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
