"""Centralized configuration for the RAG PDF QA project.

This module:
- loads environment variables from the project's `.env` file (if present)
- falls back to ``st.secrets`` when vars are unset (Streamlit Community Cloud)
- validates required settings early with clear error messages
- provides a cached singleton via `get_config()` for app/scripts to reuse
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def _project_root() -> Path:
    # `src/config.py` → project root is one directory up.
    return Path(__file__).resolve().parents[1]


def _load_env() -> None:
    """Load variables from `.env` into the process environment.

    `override=False` means real environment variables (e.g. in CI) win over `.env`.
    """

    dotenv_path = _project_root() / ".env"
    load_dotenv(dotenv_path=dotenv_path, override=False)


def _lookup_str(name: str) -> str | None:
    """Resolve a string setting: ``os.environ`` / dotenv first, then Streamlit secrets."""

    v = os.getenv(name)
    if v is not None and str(v).strip() != "":
        return str(v).strip()
    try:
        import streamlit as st

        if name in st.secrets:
            raw = st.secrets[name]
            if raw is None:
                return None
            s = str(raw).strip()
            return s if s else None
    except Exception:
        pass
    return None


def _lookup_int(name: str, default: int) -> int:
    raw = _lookup_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ConfigError(
            f"Invalid integer for {name}: {raw!r}. Expected an int."
        ) from e


def _validate_database_url_for_psycopg3(database_url: str) -> None:
    """Ensure SQLAlchemy uses the psycopg3 driver (installed as ``psycopg``).

    A plain ``postgresql://`` URL typically selects the **psycopg2** dialect, which
    triggers ``ModuleNotFoundError: No module named 'psycopg2'`` when only
    ``psycopg[binary]`` is installed.
    """

    head, sep, tail = database_url.partition("://")
    if not sep or not tail:
        return
    scheme = head.lower()
    if "psycopg2" in scheme:
        raise ConfigError(
            "DATABASE_URL uses the psycopg2 driver, but this project uses psycopg3.\n"
            "Change the URL scheme to postgresql+psycopg://... (see .env.example)."
        )
    if "+" not in scheme and scheme in ("postgresql", "postgres"):
        raise ConfigError(
            "DATABASE_URL must use the psycopg3 SQLAlchemy driver.\n"
            "Use: postgresql+psycopg://user:pass@host:5432/dbname\n"
            "Plain postgresql:// makes SQLAlchemy try psycopg2, which is not in requirements.txt.\n"
            "See .env.example or .streamlit/secrets.toml.example."
        )


@dataclass(frozen=True, slots=True)
class Config:
    # Authentication for Groq (used by `langchain-groq` to call the LLM).
    groq_api_key: str

    # Postgres connection string for your vector store (pgvector tables + metadata).
    # Example: postgresql+psycopg://user:pass@host:5432/dbname
    database_url: str

    # Embedding model used to convert chunks of PDF text into vectors.
    # This affects retrieval quality + speed + memory usage.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Vector length from the embedding model (384 for all-MiniLM-L6-v2). Required
    # for pgvector HNSW indexes and should match the model output size.
    embedding_dimensions: int = 384

    # LLM used for the final answer generation step (after retrieval).
    llm_model: str = "llama-3.3-70b-versatile"

    # Chunk size (characters) when splitting PDF text prior to embedding.
    # Larger chunks preserve more context but can reduce retrieval precision.
    chunk_size: int = 1000

    # Chunk overlap (characters) between adjacent chunks.
    # Helps prevent losing meaning at chunk boundaries.
    chunk_overlap: int = 200

    # Number of top similar chunks to retrieve per query.
    # Higher values can improve recall but increase context length + latency/cost.
    retrieval_k: int = 4

    @classmethod
    def from_env(cls) -> "Config":
        """Construct config from ``.env`` / environment variables and Streamlit secrets."""

        groq_api_key = _lookup_str("GROQ_API_KEY")
        database_url = _lookup_str("DATABASE_URL")
        missing = [
            name
            for name, value in (("GROQ_API_KEY", groq_api_key), ("DATABASE_URL", database_url))
            if value is None or value == ""
        ]
        if missing:
            raise ConfigError(
                "Missing required configuration: "
                + ", ".join(missing)
                + "\nSet them in a `.env` file (see .env.example), export them in your shell, "
                "or define them in Streamlit secrets (see .streamlit/secrets.toml.example)."
            )

        embedding_model = _lookup_str("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
        llm_model = _lookup_str("LLM_MODEL") or "llama-3.3-70b-versatile"

        chunk_size = _lookup_int("CHUNK_SIZE", 1000)
        chunk_overlap = _lookup_int("CHUNK_OVERLAP", 200)
        retrieval_k = _lookup_int("RETRIEVAL_K", 4)
        embedding_dimensions = _lookup_int("EMBEDDING_DIMENSIONS", 384)

        if chunk_size <= 0:
            raise ConfigError("CHUNK_SIZE must be > 0.")
        if chunk_overlap < 0:
            raise ConfigError("CHUNK_OVERLAP must be >= 0.")
        if chunk_overlap >= chunk_size:
            raise ConfigError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if retrieval_k <= 0:
            raise ConfigError("RETRIEVAL_K must be > 0.")
        if embedding_dimensions <= 0:
            raise ConfigError("EMBEDDING_DIMENSIONS must be > 0.")

        db_url = database_url.strip()
        _validate_database_url_for_psycopg3(db_url)

        return cls(
            groq_api_key=groq_api_key.strip(),
            database_url=db_url,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            llm_model=llm_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            retrieval_k=retrieval_k,
        )


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return a cached singleton Config instance.

    Call this once at the top of your app/script and reuse it everywhere.
    """

    _load_env()
    return Config.from_env()
