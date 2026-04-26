"""CLI: ingest all PDFs from a directory into the pgvector-backed store.

Run from the project root (``rag-pdf-qa``)::

    python -m scripts.ingest_pdfs --pdf-dir data/pdfs --clear
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from src.config import ConfigError, get_config
from src.ingestion import ingest_pipeline
from src.vectorstore import add_documents, clear_collection

COLLECTION_NAME = "pdf_chunks"

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load PDFs, chunk them, and embed into Postgres (pgvector).",
    )
    parser.add_argument(
        "--pdf-dir",
        default="data/pdfs",
        help="Directory containing .pdf files (default: data/pdfs)",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Delete and recreate the vector collection before ingesting",
    )
    return parser.parse_args(argv)


def _pdf_paths(pdf_dir: Path) -> list[Path]:
    return sorted(
        p for p in pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )


_SUPABASE_POOLER_HINT = (
    "Supabase pooler / tenant routing:\n"
    "  • Use the exact connection string from the Supabase dashboard (Database → Connection string).\n"
    "  • For hosts like *.pooler.supabase.com, the user is often postgres.<your_project_ref>, "
    "not plain postgres.\n"
    "  • Alternatively use the Direct connection host db.<project_ref>.supabase.co (user postgres) "
    "to bypass pooler tenant selection.\n"
    "  • Keep the scheme as postgresql+psycopg:// for this project."
)


def _db_failure_message(exc: BaseException) -> str:
    msg = str(exc)
    lines = [
        "Could not connect or write to Postgres using DATABASE_URL.",
        "Check that:",
        "  • DATABASE_URL in .env is correct (host, port, db name, user, password)",
        "  • the server is running and reachable from this machine",
        "  • the database exists and the user can create/use the langchain_pg_* tables",
        "  • the pgvector extension is available (CREATE EXTENSION vector)",
        f"\nDetails: {exc}",
    ]
    if _is_supabase_tenant_routing_error(msg):
        lines.extend(["", _SUPABASE_POOLER_HINT])
    return "\n".join(lines)


def _is_supabase_tenant_routing_error(message: str) -> bool:
    m = message.lower()
    return (
        "enoidentifier" in m
        or "sni_hostname" in m
        or "external_id" in m
        or "tenant identifier" in m
        or "pooler.supabase.com" in m
    )


def _looks_like_db_error(exc: BaseException) -> bool:
    """True when LangChain/SQLAlchemy/psycopg failed while opening Postgres."""

    msg = str(exc).lower()
    return any(
        s in msg
        for s in (
            "operationalerror",
            "psycopg",
            "sqlalchemy",
            "connection failed",
            "failed to create vector extension",
            "could not connect",
        )
    )


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    args = _parse_args(argv)

    pdf_dir = Path(args.pdf_dir).expanduser().resolve()
    if not pdf_dir.exists():
        print(
            f"Error: PDF directory does not exist:\n  {pdf_dir}\n"
            "Create it, add .pdf files, or pass a different --pdf-dir.",
            file=sys.stderr,
        )
        return 1
    if not pdf_dir.is_dir():
        print(
            f"Error: --pdf-dir is not a directory:\n  {pdf_dir}",
            file=sys.stderr,
        )
        return 1

    pdfs = _pdf_paths(pdf_dir)
    if not pdfs:
        print(
            f"Error: no PDF files found in:\n  {pdf_dir}\n"
            "Add files with the .pdf extension (names are case-insensitive: .PDF works).",
            file=sys.stderr,
        )
        return 1

    try:
        get_config()
    except ConfigError as e:
        print(f"Configuration error:\n{e}", file=sys.stderr)
        return 1

    try:
        if args.clear:
            logger.info("Clearing collection %r...", COLLECTION_NAME)
            clear_collection(COLLECTION_NAME)

        chunks = ingest_pipeline(str(pdf_dir))
        add_documents(chunks, COLLECTION_NAME)
    except ConfigError as e:
        print(f"Configuration error:\n{e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Ingestion error:\n{e}", file=sys.stderr)
        return 1
    except SQLAlchemyError as e:
        print(_db_failure_message(e), file=sys.stderr)
        return 1
    except OSError as e:
        # e.g. refused connection if driver surfaces errno
        print(_db_failure_message(e), file=sys.stderr)
        return 1
    except Exception as e:
        # langchain_postgres often wraps SQL errors in Exception("Failed to create vector extension: …")
        if _looks_like_db_error(e):
            print(_db_failure_message(e), file=sys.stderr)
            return 1
        raise

    n_chunks = len(chunks)
    n_pdfs = len(pdfs)
    print(
        f"Ingested {n_chunks} chunks from {n_pdfs} PDFs into collection '{COLLECTION_NAME}'"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
