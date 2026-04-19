# ⚡ axon-rag

> An asymmetric agentic RAG system that separates document intelligence (ingestion-time) from retrieval speed (query-time) — delivering agent-quality answers at standard RAG latency.

---

## The Problem This Solves

Traditional RAG has two failure modes:

1. **It breaks on non-textual data.** Feed a CSV into a standard PDF pipeline and the chunking strategy is wrong, the retrieval is wrong, and the answers are wrong.
2. **Injecting an AI Agent into the query loop is too slow.** An agent that reasons about every user question adds 10–15 seconds of latency per answer and burns API budget fast.

**axon-rag solves both by physically separating thinking from answering.**

---

## Architecture

The system is built on one core insight: a document's structure doesn't change after it's uploaded. All the hard decisions — what type is this document, how should it be chunked, which database should it live in — can be made once at upload time. By the time a user asks a question, the intelligence has already been applied.

```
                        UPLOAD TIME (slow, runs once)
                        ┌─────────────────────────────────┐
                        │                                 │
  File Upload ──────▶  Preprocessor  ──────▶  Ingestion Agent
  (.pdf/.csv/           (stratified             (LLM classifies
   .txt/.md)             sampling)               format + topic)
                              │
                    ┌─────────┴──────────┐
                    ▼                    ▼
             DENSE_TEXT            TABULAR_DATA
             RecursiveChunker      Row-by-Row
                    │                    │
                    ▼                    ▼
              ChromaDB              ChromaDB
           (topic namespace)     (topic namespace)
                    │                    │
                    └─────────┬──────────┘
                              ▼
                       db_registry.txt
                       (namespace map)

                        QUERY TIME (fast, runs every question)
                        ┌─────────────────────────────────┐
                        │                                 │
  User Question ──────▶  LLM Router  ──────▶  Retrieval Chain ──▶ Answer
                         (reads registry,      (k=6 similarity
                          picks namespace)      search + Groq LLM)
```

### The Two Layers

**Slow/Smart Layer (Ingestion)** — runs only when a document is uploaded:
- Extracts a stratified sample (beginning, middle, end) without reading the full document
- Sends the sample to an LLM agent which classifies format type and generates a topic namespace
- Routes to the correct chunking strategy based on format
- Stores chunks in the correct ChromaDB collection
- Updates a plain-text registry that the query router reads

**Fast/Dumb Layer (Querying)** — runs on every user question:
- A lightweight LLM router reads the registry and picks the correct namespace
- Standard similarity search retrieves the top 6 most relevant chunks
- Groq LLM synthesizes the answer from retrieved context only

### Why This Works

The query path contains zero agent logic. It's a router plus a retrieval chain — both are fast and cheap. All the expensive reasoning happened at upload time. This gives you agent-quality document understanding at sub-2-second query latency.

---

## Tech Stack

| Component | Technology |
|---|---|
| Orchestration | LangChain (Core, Community, Groq) |
| LLM | Groq API — Llama-3 70B |
| Embeddings | `BAAI/bge-small-en-v1.5` (HuggingFace, runs locally) |
| Vector Database | ChromaDB (local persistent storage) |
| Frontend | Streamlit |
| Duplicate Detection | SHA-256 file hashing |

---

## Features

- **Multi-format ingestion** — PDF, CSV, TXT, and Markdown supported
- **Autonomous classification** — LLM agent decides chunking strategy and namespace, no manual configuration
- **Dynamic namespace system** — topic namespaces are generated and reused intelligently across documents; the system grows without manual updates
- **Duplicate detection** — SHA-256 hashing prevents the same file from being ingested twice regardless of filename
- **Document deletion** — remove any document's chunks from the database directly from the UI
- **Zero hardcoded routing** — the router reads a live registry file, so every newly ingested document is immediately queryable
- **Source transparency** — every answer shows which file and which chunk it came from

---

## Project Structure

```
axon-rag/
│
├── app.py                  # Streamlit frontend — upload, chat, manage documents
├── ingestion_agent.py      # Core ingestion pipeline — classify, chunk, store
├── preprocessor.py         # Pre-processing bouncer — stratified sampling by file type
├── router.py               # Query router — reads registry, picks namespace
├── query.py                # QA chain builder — retrieval + Groq LLM
│
├── db_registry.txt         # Auto-managed namespace registry (created at runtime)
├── ingested_hashes.txt     # SHA-256 hash log for duplicate detection (created at runtime)
├── chroma_db/              # ChromaDB persistent storage (created at runtime)
│
├── requirements.txt
├── .env                    # Local secrets — never commit this
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python 3.9 or higher
- A free [Groq API key](https://console.groq.com) — takes 2 minutes to set up

### 1. Clone the repository

```bash
git clone https://github.com/YOURUSERNAME/axon-rag.git
cd axon-rag
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The first run will also download the embedding model (~130MB) automatically.

### 4. Add your API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

Your browser will open at `http://localhost:8501`.

---

## How To Use

**Uploading a document:**
1. Use the sidebar file uploader to select a PDF, CSV, TXT, or MD file
2. Click **Ingest Document**
3. The agent will classify the document, chunk it, and store it — this takes 5–15 seconds depending on file size
4. The Knowledge Base panel updates automatically to show the new namespace and file

**Asking questions:**
- Type any question in the chat input
- The router selects the correct namespace automatically — no need to specify which document to search
- The answer includes a namespace badge showing which database was searched and a sources panel showing exactly which chunks were used

**Managing documents:**
- Use the **Manage Documents** panel in the sidebar to delete any ingested file
- Deleting removes all chunks for that file from ChromaDB and clears its hash so it can be re-ingested if needed

---

## Deployment (Free, Zero Cost)

This system is designed to deploy for free on Streamlit Community Cloud.

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "initial commit"
git branch -M main
git remote add origin https://github.com/YOURUSERNAME/axon-rag.git
git push -u origin main
```

Make sure `.env` and `chroma_db/` are in your `.gitignore` — they should never be committed.

### 2. Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
2. Click **New app**
3. Select your repository, set branch to `main`, set main file path to `app.py`
4. Click **Deploy**

### 3. Add your API key as a secret

In the Streamlit dashboard, go to **Settings → Secrets** and add:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

Your app will be live at a public URL within minutes.

> **Note on ChromaDB in deployment:** Streamlit Community Cloud has an ephemeral filesystem — uploaded documents and ChromaDB data will reset on each deployment. For a persistent production deployment, swap ChromaDB for a hosted vector database such as Pinecone or Qdrant. This is a one-function swap in `ingestion_agent.py` and `query.py`.

---

## Known Limitations & Roadmap

**Current limitations:**
- Query router occasionally misroutes on questions with ambiguous domain signals — a two-step reasoning prompt is the planned fix
- Cross-namespace queries (questions that span two document types) are not yet supported — the router picks one namespace per query
- ChromaDB on Streamlit Community Cloud is ephemeral — a hosted vector DB is needed for persistent cloud deployment

**Planned improvements:**
- [ ] Swap ChromaDB for Pinecone/Qdrant for persistent cloud storage
- [ ] Add multi-namespace routing for cross-domain questions
- [ ] Add DOCX and XLSX support to the preprocessor
- [ ] Improve router with two-step domain reasoning
- [ ] Add ingestion quality scoring — agent rates its own confidence in the classification

---

## Why "axon"?

An axon is the nerve fiber that transmits signals from a neuron to its target — fast, directional, and dedicated to a single job. The query path in this system works the same way: all the thinking happened upstream, the signal just needs to travel fast. The name fits.

---
