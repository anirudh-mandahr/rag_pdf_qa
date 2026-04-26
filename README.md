# rag-pdf-qa

![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

**End-to-end RAG over PDFs:** chunk and embed documents into **Postgres + pgvector**, retrieve relevant passages, and answer questions with **Groq** behind a **Streamlit** chat UI—wired with **LangChain LCEL**.

```mermaid
flowchart LR
  subgraph ingest["Ingestion (offline)"]
    PDF[PDF folder] --> Load[PyPDFLoader]
    Load --> Split[RecursiveCharacterTextSplitter]
    Split --> Emb[HuggingFace embeddings]
    Emb --> PG[(Postgres + pgvector)]
  end
  subgraph query["Query (online)"]
    U[User question] --> R[Retriever]
    PG --> R
    R --> P[Chat prompt + context]
    P --> L[Groq LLM]
    L --> A[Grounded answer]
  end
```

---

## Demo

> **Placeholder:** Add a short screen recording (GIF/MP4) or screenshot of the Streamlit app showing a question, the answer with citations, and the **Sources** expander.

---

## What this project demonstrates

- **RAG architecture** — retrieve-then-read: evidence from your corpus is injected into the prompt before generation.
- **LangChain** — **LCEL** (`|` composition, `RunnableParallel`, lazy runnables), **PyPDF** document loading, **RecursiveCharacterTextSplitter**, **PGVector** retrievers, and **chat** chains with `ChatPromptTemplate`.
- **pgvector** — store embeddings in Postgres and run **vector similarity search** (cosine) in the same database as metadata.
- **Hugging Face sentence-transformers** — local (or cached) **dense embeddings** via `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2` by default).
- **Prompt engineering** — system rules for **context-only** answers, **anti-hallucination** fallback text, and **inline source citations** (`[Source: filename, page X]`).
- **Streamlit** — fast **chat UI** with sidebar controls, session history, and a sources panel for debugging and trust.

---

## Architecture

### Ingestion pipeline

1. **Load** each PDF in a folder with LangChain’s `PyPDFLoader` (one `Document` per page; metadata: `source`, `page`).
2. **Split** pages into overlapping chunks with `RecursiveCharacterTextSplitter` (character-based, hierarchy-aware separators).
3. **Embed** each chunk with the configured sentence-transformer model.
4. **Upsert** vectors + text + JSONB metadata into **`langchain_pg_embedding`** via `langchain-postgres` `PGVector`.

Optional: after bulk ingest, create an **HNSW** index for scalable ANN search (`scripts/create_index.py`).

### Query pipeline

1. **Embed** the user question with the **same** embedding model.
2. **Retrieve** top-**k** chunks by **cosine distance** from pgvector (optional **MMR** in code for diversity).
3. **Format** chunks into a single context string with visible source headers.
4. **Generate** an answer with **ChatGroq** using a grounded system prompt and `temperature=0`.
5. **UI** shows the reply and an expandable list of sources (snippet + cosine distance when available).

```mermaid
flowchart TB
  subgraph ingestion["Ingestion pipeline"]
    D[data/pdfs/*.pdf] --> L[PyPDFLoader]
    L --> T[RecursiveCharacterTextSplitter]
    T --> E[HuggingFaceEmbeddings]
    E --> V[PGVector.add_documents]
    V --> DB[(langchain_pg_embedding)]
  end
  subgraph qpipeline["Query pipeline"]
    Q[Question] --> EQ[HuggingFaceEmbeddings]
    EQ --> SR[similarity_search / retriever]
    DB --> SR
    SR --> FD[format_docs]
    FD --> PT[ChatPromptTemplate]
    PT --> GQ[ChatGroq]
    GQ --> OP[StrOutputParser / UI]
  end
```

---

## Tech stack

| Component | Choice | Why |
|-----------|--------|-----|
| Orchestration | **LangChain + LCEL** | Composable runnables, async/streaming-friendly, explicit dataflow vs monolithic chains |
| Vector store | **Postgres + pgvector** via **langchain-postgres** | One DB for vectors + metadata + ACID; no separate vector DB to operate |
| Embeddings | **sentence-transformers** (`all-MiniLM-L6-v2`) | Strong speed/quality tradeoff for short text; runs locally after download |
| LLM | **Groq** (`ChatGroq`) | Fast inference for demos; API key–based, no local GPU required |
| PDF I/O | **pypdf** / **PyPDFLoader** | Simple page-level load; good for text-first PDFs |
| DB driver | **psycopg 3** (`postgresql+psycopg://`) | Matches SQLAlchemy + langchain-postgres; avoids psycopg2 |
| UI | **Streamlit** | Minutes to a credible chat demo; `st.cache_resource` for the chain |
| Config | **python-dotenv** + dataclass + **`st.secrets`** | Local `.env`; [Streamlit Community Cloud](https://streamlit.io/cloud) dashboard secrets |

---

## Setup

### Prerequisites

- **Python 3.11+** (recommended: install via [Homebrew](https://brew.sh) or [pyenv](https://github.com/pyenv/pyenv) so `python3.11` is explicit).
- **Postgres with pgvector** — a **free [Supabase](https://supabase.com)** project is enough: enable the **vector** extension and use the dashboard **connection string**.
- **Groq API key** — free tier at [console.groq.com](https://console.groq.com).

### Step-by-step

1. **Clone** this repository and enter the project directory:

   ```bash
   git clone <your-fork-or-repo-url> rag-pdf-qa
   cd rag-pdf-qa
   ```

2. **Create a virtual environment** with Python 3.11+:

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -U pip
   pip install -r requirements.txt
   ```

4. **Environment file**

   ```bash
   cp .env.example .env
   ```

   Edit `.env`:

   - **`GROQ_API_KEY`** — from Groq.
   - **`DATABASE_URL`** — must use the **psycopg3** SQLAlchemy form:  
     `postgresql+psycopg://USER:PASSWORD@HOST:PORT/DATABASE`  
     (Plain `postgresql://` often makes SQLAlchemy pick **psycopg2**, which this repo does not install.)

   **Supabase notes**

   - In the Supabase dashboard: **Database → Extensions → enable `vector`**.
   - Prefer the **exact** URI from **Database → Connection string** (URI). If you use the **pooler** host, the username is often `postgres.<project_ref>`, not only `postgres`. If you see *tenant identifier* / SNI errors, compare with the dashboard string or use the **direct** `db.<project>.supabase.co` connection.

   Optional env vars (see `src/config.py`): `EMBEDDING_MODEL`, `LLM_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_K`.

5. **Ingest PDFs** into collection `pdf_chunks` (default):

   ```bash
   # put PDFs under data/pdfs/
   python -m scripts.ingest_pdfs --pdf-dir data/pdfs
   ```

   Re-ingest from scratch during development:

   ```bash
   python -m scripts.ingest_pdfs --pdf-dir data/pdfs --clear
   ```

6. **(Recommended) HNSW index** after you have a non-trivial number of chunks:

   ```bash
   python -m scripts.create_index
   ```

7. **Run the app**

   ```bash
   streamlit run app.py
   ```

---

## Deploy (Streamlit Community Cloud)

The hosted app is **query-only**: it reuses the same **Supabase (or Postgres) database** you populated locally. There is no PDF upload or ingest in `app.py`, so you must **ingest chunks into pgvector before** users open the cloud URL.

1. **Push this repo to GitHub** (public repo, or private with your Streamlit account connected).

2. **Create an app** at [share.streamlit.io](https://share.streamlit.io): pick the repo, branch, and set **Main file path** to `app.py`.

3. **Secrets** — in the app’s **Settings → Secrets**, paste TOML in the same shape as [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example):
   - **`GROQ_API_KEY`**
   - **`DATABASE_URL`** — still use **`postgresql+psycopg://...`** (same value as local `.env`).

   Optional keys (`EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, etc.) work the same as environment variables.

4. **Load data first** — on your machine (with `.env` pointing at the **same** `DATABASE_URL`):

   ```bash
   python -m scripts.ingest_pdfs --pdf-dir data/pdfs
   python -m scripts.create_index   # optional but recommended
   ```

   The cloud app only **embeds the user question** and reads vectors from Postgres; it does not ship your `data/pdfs/` folder.

5. **Cold start** — the first request may download **sentence-transformers** / **PyTorch** CPU wheels and the MiniLM weights into the container cache; later loads are faster.

**`requirements.txt` on the free tier:** there are **no GPU-only** packages pinned. **`sentence-transformers`** pulls **PyTorch CPU** wheels on Linux, which is appropriate for **`all-MiniLM-L6-v2`** inference on Streamlit Cloud.

**`packages.txt`:** none required for this stack (`psycopg[binary]` and PyTorch CPU wheels do not need extra apt libs on typical Streamlit builders). If you change dependencies (e.g. OpenCV), add apt packages per [Streamlit docs](https://docs.streamlit.io/streamlit-community-cloud/deploy-your-app#apt-get-dependencies).

---

## Project structure

```text
rag-pdf-qa/
├── app.py                 # Streamlit chat UI
├── requirements.txt
├── README.md
├── LICENSE
├── .env.example
├── .streamlit/
│   └── secrets.toml.example   # Template for Cloud / local secrets
├── .gitignore
├── data/
│   └── pdfs/              # Your PDFs (gitignored)
├── scripts/
│   ├── __init__.py
│   ├── ingest_pdfs.py     # CLI: folder → chunks → PGVector
│   ├── create_index.py    # CLI: HNSW index on langchain_pg_embedding
│   └── test_chain.py      # Smoke test: lazy load + first invoke
└── src/
    ├── __init__.py
    ├── config.py          # Env loading + Config dataclass
    ├── ingestion.py       # Load PDFs, chunk, ingest_pipeline
    ├── vectorstore.py     # Embeddings, PGVector, add/clear, HNSW DDL
    ├── retriever.py       # Retriever + similarity_search_with_score
    ├── prompts.py         # ChatPromptTemplate + format_docs
    └── chain.py           # LCEL RAG chains (lazy retriever/LLM)
```

---

## Design decisions

These choices are intentional—not copy-paste defaults from a single tutorial.

### Chunk size and overlap (defaults: 1000 / 200 characters)

- **Chunk size** trades **retrieval precision** vs **context per hit**. Small chunks localize facts better but split arguments across boundaries; large chunks preserve narrative but add noise to the top‑k.
- **Overlap** reduces the chance that a sentence sitting on a cut boundary appears in **no** chunk verbatim, which hurts both embedding quality and user trust.

### Retrieval **k** (default: 4)

- **k** is the number of chunks stuffed into the prompt. Too few: missed evidence. Too many: higher **latency**, **cost**, and **dilution** (the model attends to marginally relevant text). Four is a pragmatic default for MiniLM-sized chunks; the Streamlit sidebar lets you tune 1–10 without redeploying.

### Cosine vs L2 distance

- **Cosine** compares **direction** in embedding space and pairs naturally with **L2-normalized** sentence embeddings (common for MiniLM-style models). **L2** treats magnitude as signal—better when that is true for your embedding model. Mixing metric and model geometry yields misleading rankings.

### HNSW indexing

- Without an index, similarity search trends toward **O(n)** scans—OK for demos, not for large tables. **HNSW** is an **approximate** graph index: **sublinear** query time, extra **memory**, and a small **recall** gap vs brute force. We use **`vector_cosine_ops`** so the index matches **cosine** queries issued by PGVector.
- pgvector only builds HNSW on a **typed** ``vector(n)`` column. LangChain may create a dimensionless ``vector`` column first; ``scripts/create_index.py`` runs an ``ALTER COLUMN ... TYPE vector(n)`` using ``EMBEDDING_DIMENSIONS`` (default **384** for `all-MiniLM-L6-v2`) before ``CREATE INDEX``. If you change embedding models, set ``EMBEDDING_DIMENSIONS`` to that model’s output size.

### MMR vs plain similarity

- **Similarity** ranks the single closest vectors—great when chunks are diverse.
- **MMR** penalizes redundancy among top results—useful when many chunks are **near-duplicates** (same page, boilerplate). This repo defaults to similarity; MMR is available on the retriever API for experimentation.

### `temperature = 0` for the LLM

- For **grounded QA**, we want the model to stick to **high-likelihood** continuations conditioned on the retrieved context, not to **sample** creative phrasing. Lower temperature does **not** replace good retrieval or citations, but it reduces gratuitous paraphrase drift.

---

## Limitations and future work

**Current limitations (honest)**

- **No cross-encoder or reranking** — order is vector similarity only; a reranker would often sharpen the top‑k.
- **No query expansion** — single embedding of the raw question; no HyDE, step-back, or multi-query retrieval.
- **Single-shot RAG per turn** — the UI keeps **chat history** for display, but the chain does not implement full **conversational memory** or query rewriting over prior turns.
- **No evaluation harness** — no RAGAS/BEIR-style metrics in-repo; quality is eyeball-only.
- **PDF text only** — scanned PDFs without OCR will look empty; tables/figures are not specialized.

**Future improvements**

- Add a **Cohere / cross-encoder reranker** on top-k candidates.
- Add **RAGAS** (or similar) for regression-style eval on a fixed Q/A set.
- **Hybrid search** (BM25 + dense) for keyword-heavy queries (IDs, defined terms).
- **LangGraph** for agentic flows (tool use, self-critique, multi-step retrieval).

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).
