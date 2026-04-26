"""CLI: create the pgvector HNSW index on ``langchain_pg_embedding``.

Run from the project root::

    python -m scripts.create_index
"""

from __future__ import annotations

import logging
import sys

from src.config import ConfigError, get_config
from src.vectorstore import create_hnsw_index

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        get_config()
    except ConfigError as e:
        print(f"Configuration error:\n{e}", file=sys.stderr)
        return 1
    try:
        create_hnsw_index()
    except Exception as e:
        print(
            "Failed to create index. Check DATABASE_URL, pgvector extension, "
            "that langchain_pg_embedding exists, and EMBEDDING_DIMENSIONS matches "
            f"your model (384 for all-MiniLM-L6-v2).\n{e}",
            file=sys.stderr,
        )
        return 1
    print("HNSW index ready (created or already present).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
