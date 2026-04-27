# rag-pdf-qa

![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

**End-to-end RAG over PDFs:** chunk and embed documents into **Postgres + pgvector**, retrieve relevant passages, and answer questions with **Groq** behind a **Streamlit** chat UI—wired with **LangChain LCEL**.

```mermaid
flowchart LR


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

**Try the app live:** [**https://ragpdfapp-mnhbz3r9xt2pjr26freiwg.streamlit.app**](https://ragpdfapp-mnhbz3r9xt2pjr26freiwg.streamlit.app)

### Pre-loaded Corpus

The demo is pre-loaded with the **fiscal year 2023 Form 10-K annual reports** for:

- **Apple Inc.** — fiscal year ended September 30, 2023 (~80 pages)
- **Microsoft Corporation** — fiscal year ended June 30, 2023 (~116 pages)

Together, that's ~200 pages and roughly 600+ vector-indexed chunks covering business operations, risk factors, financial statements, MD&A, legal proceedings, and corporate governance.

### Sample Questions to Try

The questions below are organized by what they demonstrate about the system. Click any question, paste it into the chat, and watch the retrieval + grounded answer + source citations come back.

#### 🔍 Semantic retrieval (matches meaning, not just keywords)

These work because the embedding model finds chunks by *meaning*, not exact word match.

- *"How does Microsoft make money from cloud services?"*
- *"What does Apple say about supply chain concentration in China?"*
- *"How is Microsoft handling competition from AI startups?"*
- *"What are the biggest geopolitical risks Apple discloses?"*

#### 📊 Precise factual lookup with citations

Specific numbers and facts buried deep in financial statements — retrieved with page references.

- *"What was Apple's total net sales in fiscal 2023?"* (expect: $383.3B)
- *"How many full-time employees did Apple have as of September 30, 2023?"* (Fails: Read Limitations.)
- *"What was Microsoft's revenue from Intelligent Cloud in fiscal 2023?"*
- *"How much did Apple spend on R&D in 2023?"* (expect: $29.9B)
- *"What's the breakdown of Apple's net sales by geographic segment?"*

#### ⚖️ Risk factors and legal proceedings

10-K Risk Factors sections are where companies disclose what their lawyers actually worry about.

- *"What does Apple say about the Masimo lawsuit and Apple Watch?"*
- *"What's the status of Apple's Epic Games antitrust case?"*
- *"What cybersecurity risks does Apple disclose?"*
- *"What does Microsoft say about AI as both a risk and an opportunity?"*
- *"What does Apple say about the EU Digital Markets Act?"*

#### 🌍 Cross-document comparison

These showcase a known limitation of vanilla RAG — vector retrieval doesn't guarantee balanced coverage across documents. Watch the sources panel to see which doc(s) the chunks came from.

- *"Compare how Apple and Microsoft describe AI-related risks."*
- *"Which company spent more on R&D in 2023, Apple or Microsoft?"*
- *"How do Apple and Microsoft each describe their competitive moats?"*

#### 🛡️ Grounded refusal (anti-hallucination)

The system is prompted to refuse rather than confabulate when the answer isn't in the corpus. These should produce honest "I don't have enough information" responses.

- *"What was Apple's stock price yesterday?"* (not in the 10-K)
- *"What does Google say about quantum computing?"* (Google isn't in the corpus)
- *"What's Apple's roadmap for 2025?"* (the 10-K only covers fiscal 2023)
- *"How does Tesla compare to Apple on EV strategy?"* (Tesla isn't in the corpus)

### What to Look For

When you ask a question, the response includes:

- The grounded answer — synthesized by **Llama 3.3 70B** (via **Groq**) from the retrieved context
- Inline citations — `[Source: filename, page X]` pointing to the exact page in the original 10-K
- 📄 **Sources expander** — the actual retrieved chunks plus either:
  - **Rerank score** _(higher = more relevant)_ when the reranker is enabled, or
  - **Cosine distance** _(lower = more similar)_ when reranking is disabled

The **lower** the cosine distance, the more semantically similar the chunk is to your question.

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
    ├── retriever.py       # Retriever, similarity_search_with_score, cross-encoder rerank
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

### Cross-encoder reranking (Streamlit)

- Optional **sidebar** toggle (on by default): fetch **20** candidates with the bi-encoder, then re-rank with **`cross-encoder/ms-marco-MiniLM-L-6-v2`** and take the top **k** for the LLM. Joint query–chunk scoring improves **factual** precision vs encoding the query and chunks independently; the model loads on **first reranked query**, not at app startup.

### `temperature = 0` for the LLM

- For **grounded QA**, we want the model to stick to **high-likelihood** continuations conditioned on the retrieved context, not to **sample** creative phrasing. Lower temperature does **not** replace good retrieval or citations, but it reduces gratuitous paraphrase drift.

---

## Limitations and future work

**Current limitations (honest)**

- **Reranking is optional** — with the checkbox off, order is vector similarity only.
- **No query expansion** — single embedding of the raw question; no HyDE, step-back, or multi-query retrieval.
- **Single-shot RAG per turn** — the UI keeps **chat history** for display, but the chain does not implement full **conversational memory** or query rewriting over prior turns.
- **No evaluation harness** — no RAGAS/BEIR-style metrics in-repo; quality is eyeball-only.
- **PDF text only** — scanned PDFs without OCR will look empty; tables/figures are not specialized.

**Retrieval quality: known limitations**

This is a vanilla RAG implementation using a single dense bi-encoder (MiniLM-L6)
over fixed 1000-character chunks. During testing, I identified a class of
queries where retrieval underperforms: questions where the user's natural
phrasing diverges sharply from the document's register.

For example, "how many employees does Apple have" can fail because the query
embedding lands in a region of vector space dominated by financial-disclosure
language. The actual headcount disclosure in the 10-K's Human Capital section
("approximately 161,000 full-time equivalent employees") is one sentence buried
in HR prose, and its chunk embedding doesn't compete well against pure numerical
tables.

I diagnosed this by:

1. Confirming via direct SQL that the chunk is correctly indexed
2. Running the bi-encoder retrieval directly on multiple query phrasings
3. Enabling the cross-encoder reranker (which couldn't help — the chunk wasn't in
   the bi-encoder's candidate pool)

Production fixes I'd implement next, ranked by ROI:

- **Hybrid retrieval (BM25 + vector)**: BM25 would heavily weight rare terms like
  "161,000" and surface the chunk via lexical match.
- **Domain-tuned or larger embeddings**: Models like `voyage-finance-2` or
  `bge-large` can better capture financial-document register.
- **Smaller, structure-aware chunks**: Split by section heading (or layout)
  rather than fixed character count to isolate key facts into retrievable units.
- **Query rewriting (HyDE)**: Generate a hypothetical answer with the LLM, embed
  that, and retrieve against it to bridge the query–document register gap.

**Future improvements**

- Add a **hosted reranker** (e.g. Cohere) as an alternative to the local cross-encoder.
- Add **RAGAS** (or similar) for regression-style eval on a fixed Q/A set.
- **Hybrid search** (BM25 + dense) for keyword-heavy queries (IDs, defined terms).
- **LangGraph** for agentic flows (tool use, self-critique, multi-step retrieval).

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).
