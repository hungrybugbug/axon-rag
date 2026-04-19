import os
import json
import hashlib
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
import pandas as pd
import chromadb

from preprocessor import extract_sample

load_dotenv()

CHROMA_PATH = "chroma_db"
REGISTRY_FILE = "db_registry.txt"
HASH_REGISTRY = "ingested_hashes.txt"  # tracks ingested file hashes


# ─────────────────────────────────────────────
# DUPLICATE DETECTION
# ─────────────────────────────────────────────

def compute_file_hash(file_path: str) -> str:
    """Compute SHA256 hash of file contents."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def is_already_ingested(file_hash: str) -> bool:
    """Check if this exact file has been ingested before."""
    if not os.path.exists(HASH_REGISTRY):
        return False
    with open(HASH_REGISTRY, "r") as f:
        ingested = f.read().splitlines()
    return file_hash in ingested


def register_hash(file_hash: str, file_name: str):
    """Record this file's hash so it can't be re-ingested."""
    with open(HASH_REGISTRY, "a") as f:
        f.write(f"{file_hash}  {file_name}\n")
    print(f"[DupeGuard] Hash registered for: {file_name}")


# ─────────────────────────────────────────────
# STEP 1: AGENT CLASSIFICATION
# ─────────────────────────────────────────────

def classify_document(sample: dict) -> dict:
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    existing_namespaces = ""
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r") as f:
            existing_namespaces = f.read().strip()

    if existing_namespaces:
        namespace_context = f"""
Existing namespaces already in the system:
{existing_namespaces}

IMPORTANT: If this document clearly belongs to one of the existing namespaces above,
reuse that exact namespace name. Only create a new namespace if the topic is
genuinely different from ALL existing ones. Be broad, not granular —
'legal_studies' covers constitutional law, case studies, and court proceedings.
'ai_research' covers all ML/AI papers regardless of specific topic.
"""
    else:
        namespace_context = "No existing namespaces yet. Create an appropriate one."

    prompt = f"""You are an Enterprise Data Architect. Analyze this document sample and classify it.

Document Sample:
{sample['sample_text']}

{namespace_context}

You must respond with ONLY a raw JSON object — no explanation, no markdown, no backticks.
Match this exact schema:

{{
  "format_type": "DENSE_TEXT" or "TABULAR_DATA" or "CODE_LOGS",
  "topic_namespace": "lowercase_underscore_topic_name — reuse existing if appropriate",
  "recommended_chunk_size": <integer between 300 and 800>,
  "namespace_description": "One sentence describing the BROADER topic this namespace covers."
}}

Rules:
- format_type drives chunking strategy. DENSE_TEXT = prose/paragraphs. TABULAR_DATA = rows/columns. CODE_LOGS = code or logs.
- topic_namespace: PREFER reusing existing namespaces. Only create new ones for genuinely new topics.
- Think in broad academic disciplines: legal_studies, ai_research, medical_literature, financial_reports, political_science.
- recommended_chunk_size: use 400-600 for dense academic/technical text. Never exceed 800.
- namespace_description should describe the FULL SCOPE of the namespace, not just this document.

JSON:"""

    response = llm.invoke(prompt)
    raw = response.content.strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        classification = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[Agent] JSON parse error: {e}")
        print(f"[Agent] Raw response was: {raw}")
        raise

    required_keys = ["format_type", "topic_namespace",
                     "recommended_chunk_size", "namespace_description"]
    for key in required_keys:
        if key not in classification:
            raise ValueError(f"[Agent] Missing key in classification: '{key}'")

    print(f"[Agent] Classification result:")
    print(f"        Format type    : {classification['format_type']}")
    print(f"        Topic namespace: {classification['topic_namespace']}")
    print(f"        Chunk size     : {classification['recommended_chunk_size']}")
    print(f"        Description    : {classification['namespace_description']}")

    return classification


# ─────────────────────────────────────────────
# STEP 2: CHUNKING STRATEGIES
# ─────────────────────────────────────────────

def chunk_dense_text(file_path: str, chunk_size: int, ext: str) -> list:
    """
    Reliable fixed-size chunking for all prose documents.
    Uses RecursiveCharacterTextSplitter — predictable, fast, thorough.
    chunk_size capped at 600 to keep chunks focused and retrievable.
    """
    # cap chunk size — agent sometimes recommends too large
    chunk_size = min(chunk_size, 600)
    chunk_overlap = int(chunk_size * 0.15)  # 15% overlap preserves context at boundaries

    print(f"[Chunker] Strategy: RecursiveCharacter "
          f"(size={chunk_size}, overlap={chunk_overlap})")

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        # preserve page metadata through splitting
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)

    else:  # .txt or .md
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            full_text = f.read()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.create_documents(
            [full_text],
            metadatas=[{"source": file_path}]
        )

    print(f"[Chunker] Produced {len(chunks)} chunks.")
    return chunks


def chunk_tabular(file_path: str) -> list:
    """One document per row for CSV files."""
    print("[Chunker] Strategy: Row-by-Row (1 row = 1 document)")
    df = pd.read_csv(file_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    documents = []
    for i, row in df.iterrows():
        row_text = "\n".join([f"{col}: {val}" for col, val in row.items()])
        documents.append(Document(
            page_content=row_text,
            metadata={"row_index": i, "source": file_path}
        ))

    print(f"[Chunker] Produced {len(documents)} row documents.")
    return documents


def chunk_code_logs(file_path: str, chunk_size: int) -> list:
    """Fixed-size chunking for code and logs."""
    print(f"[Chunker] Strategy: Fixed RecursiveCharacter (chunk_size={chunk_size})")
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        full_text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=30,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.create_documents(
        [full_text],
        metadatas=[{"source": file_path}]
    )
    print(f"[Chunker] Produced {len(chunks)} code/log chunks.")
    return chunks


# ─────────────────────────────────────────────
# STEP 3: STORE TO CHROMADB
# ─────────────────────────────────────────────

def store_chunks(chunks: list, namespace: str, source_file: str) -> None:
    """
    Embed and store chunks. Before storing, delete any existing
    chunks from the same source file to prevent duplicates.
    """
    print(f"[Storage] Checking for existing chunks from: {source_file}")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
    )

    # connect directly to delete stale chunks from same source
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    existing_collections = [c.name for c in client.list_collections()]

    if namespace in existing_collections:
        collection = client.get_collection(namespace)
        # find all chunks whose source matches this file
        results = collection.get(include=["metadatas"])
        ids_to_delete = []
        source_basename = os.path.basename(source_file)
        for doc_id, meta in zip(results["ids"], results["metadatas"]):
            if meta and os.path.basename(
                    meta.get("source", "")) == source_basename:
                ids_to_delete.append(doc_id)

        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
            print(f"[Storage] Removed {len(ids_to_delete)} stale chunks "
                  f"from '{source_basename}'")
        else:
            print(f"[Storage] No existing chunks found for '{source_basename}'")

    # tag each chunk with namespace metadata
    for chunk in chunks:
        chunk.metadata["namespace"] = namespace

    # store fresh chunks
    print(f"[Storage] Embedding and storing {len(chunks)} chunks "
          f"to namespace '{namespace}'...")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=namespace,
        persist_directory=CHROMA_PATH,
    )
    print(f"[Storage] Done.")


# ─────────────────────────────────────────────
# STEP 4: REGISTRY UPDATE
# ─────────────────────────────────────────────

def update_registry(namespace: str, description: str) -> None:
    entry = f"[Namespace: {namespace}] - {description}\n"
    lines = []

    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r") as f:
            lines = f.readlines()

    updated = False
    for i, line in enumerate(lines):
        if f"[Namespace: {namespace}]" in line:
            lines[i] = entry
            updated = True
            break

    if not updated:
        lines.append(entry)

    with open(REGISTRY_FILE, "w") as f:
        f.writelines(lines)

    action = "Updated" if updated else "Registered"
    print(f"[Registry] {action} namespace: '{namespace}'")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def ingest_file(file_path: str) -> dict:
    """
    Full ingestion pipeline. Returns a result dict so the UI
    can display meaningful feedback.
    """
    print(f"\n{'='*55}")
    print(f"Ingestion Agent — Processing: {file_path}")
    print(f"{'='*55}")

    # ── duplicate check ──
    file_hash = compute_file_hash(file_path)
    file_name = os.path.basename(file_path)

    if is_already_ingested(file_hash):
        print(f"[DupeGuard] Duplicate detected: '{file_name}' already ingested.")
        return {
            "status": "duplicate",
            "message": f"'{file_name}' has already been ingested. Skipping.",
            "namespace": None,
            "chunks": 0,
        }

    # ── preprocess ──
    sample = extract_sample(file_path)

    # ── classify ──
    classification = classify_document(sample)
    format_type = classification["format_type"]
    namespace = classification["topic_namespace"]
    chunk_size = classification["recommended_chunk_size"]
    description = classification["namespace_description"]
    ext = sample["extension"]

    # ── chunk ──
    if format_type == "DENSE_TEXT":
        chunks = chunk_dense_text(file_path, chunk_size, ext)
    elif format_type == "TABULAR_DATA":
        chunks = chunk_tabular(file_path)
    elif format_type == "CODE_LOGS":
        chunks = chunk_code_logs(file_path, chunk_size)
    else:
        raise ValueError(f"Unknown format_type: '{format_type}'")

    # ── store (with stale chunk cleanup) ──
    store_chunks(chunks, namespace, file_path)

    # ── update registry ──
    update_registry(namespace, description)

    # ── register hash ──
    register_hash(file_hash, file_name)

    print(f"\n✓ Ingestion complete.")
    print(f"  Namespace: {namespace}")
    print(f"  Chunks   : {len(chunks)}")
    print(f"{'='*55}\n")

    return {
        "status": "success",
        "message": f"Successfully ingested into '{namespace}'",
        "namespace": namespace,
        "chunks": len(chunks),
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ingestion_agent.py <file_path>")
        sys.exit(1)
    result = ingest_file(sys.argv[1])
    print(result)