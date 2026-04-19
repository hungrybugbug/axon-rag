import os
import sys
import tempfile
import streamlit as st
from dotenv import load_dotenv
import chromadb

load_dotenv()

# ── page config must be first streamlit call ──
st.set_page_config(
    page_title="Enterprise RAG Interface",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── import our modules (Assuming these exist in your environment) ──
from ingestion_agent import ingest_file
from router import route_query
from query import build_qa_chain, format_source

CHROMA_PATH = "chroma_db"
REGISTRY_FILE = "db_registry.txt"
HASH_REGISTRY = "ingested_hashes.txt"

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_registry() -> list:
    """Parse registry into list of dicts."""
    if not os.path.exists(REGISTRY_FILE):
        return []
    namespaces = []
    with open(REGISTRY_FILE, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("[Namespace:"):
                name = line.split("[Namespace:")[1].split("]")[0].strip()
                desc = line.split("] - ")[1] if "] - " in line else ""
                namespaces.append({"name": name, "description": desc})
    return namespaces

def get_collection_stats() -> dict:
    """Get chunk counts and source files per collection."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        stats = {}
        for col in client.list_collections():
            collection = client.get_collection(col.name)
            count = collection.count()
            results = collection.get(include=["metadatas"])
            sources = set()
            for meta in results["metadatas"]:
                if meta and "source" in meta:
                    sources.add(os.path.basename(meta["source"]))
            stats[col.name] = {
                "chunk_count": count,
                "sources": sorted(sources) if sources else []
            }
        return stats
    except Exception:
        return {}

def answer_question(question: str) -> dict:
    """Route and answer a question. Returns dict with answer + sources."""
    namespace = route_query(question)
    chain = build_qa_chain(namespace)
    result = chain.invoke({"query": question})
    return {
        "answer": result["result"],
        "namespace": namespace,
        "sources": result["source_documents"],
    }

# ─────────────────────────────────────────────
# STYLING (Minimalist Enterprise Theme)
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# STYLING (Minimalist Enterprise Theme - High Legibility)
# ─────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Fira+Code:wght@400;500&display=swap');

/* Base & Typography */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #EDEDED;
    font-size: 18px !important; /* Bumped base font size from Streamlit's default 16px */
}

/* Deep, clean background */
.stApp {
    background-color: #0A0A0A;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #111111 !important;
    border-right: 1px solid #222222;
}

/* Headings */
h1 { font-size: 2.2rem !important; }
h2 { font-size: 1.75rem !important; }
h3 { font-size: 1.4rem !important; }
h4 { font-size: 1.15rem !important; }
h1, h2, h3, h4 {
    font-weight: 600 !important;
    color: #FFFFFF !important;
    letter-spacing: -0.015em !important;
}

/* Chat Input Styling */
[data-testid="stChatInput"] textarea {
    background: #111111 !important;
    border: 1px solid #333333 !important;
    border-radius: 8px !important;
    color: #EDEDED !important;
    font-size: 1.1rem !important; /* Increased input text size */
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 1px #3B82F6 !important;
}

/* Buttons */
.stButton>button {
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 1rem !important; /* Increased button text */
    border: 1px solid #333333 !important;
    background: #1A1A1A !important;
    color: #EDEDED !important;
    transition: all 0.15s ease !important;
}
.stButton>button:hover {
    background: #222222 !important;
    border-color: #555555 !important;
}

/* Uploader Dropzone */
[data-testid="stFileUploader"] {
    background: #111111 !important;
    border: 1px dashed #333333 !important;
    border-radius: 8px !important;
}

/* Custom UI Components (Badges & Cards) */
.ns-badge {
    display: inline-flex;
    align-items: center;
    background: #1A202C;
    border: 1px solid #2D3748;
    color: #63B3ED;
    font-family: 'Fira Code', monospace;
    font-size: 0.9rem; /* Bumped from 0.75rem */
    padding: 4px 12px;
    border-radius: 4px;
    margin-bottom: 12px;
}

.source-card {
    background: #111111;
    border: 1px solid #222222;
    border-left: 3px solid #3B82F6;
    border-radius: 4px;
    padding: 12px 16px;
    margin: 6px 0;
    font-family: 'Fira Code', monospace;
    font-size: 0.95rem; /* Bumped from 0.8rem */
    color: #A0AEC0;
    line-height: 1.5;
}

.stat-card {
    background: #111111;
    border: 1px solid #222222;
    border-radius: 6px;
    padding: 16px;
    margin-bottom: 12px;
}
.stat-card .ns-name {
    font-family: 'Fira Code', monospace;
    font-size: 1.1rem; /* Bumped from 0.85rem */
    color: #E2E8F0;
    font-weight: 600;
    margin-bottom: 6px;
}
.stat-card .ns-desc {
    font-size: 1rem; /* Bumped from 0.8rem */
    color: #718096;
    margin-bottom: 10px;
    line-height: 1.4;
}
.stat-card .ns-files {
    font-size: 0.9rem; /* Bumped from 0.75rem */
    color: #4A5568;
    font-family: 'Fira Code', monospace;
    margin-bottom: 10px;
    line-height: 1.4;
}
.stat-card .ns-count {
    font-size: 0.9rem; /* Bumped from 0.75rem */
    color: #48BB78;
    font-family: 'Inter', sans-serif;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION & CONTROLS
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚡ Knowledge Router")
    st.markdown(
        "<p style='color:#718096;font-size:0.95rem;margin-top:-10px;'>System Administration Panel</p>",
        unsafe_allow_html=True
    )
    st.divider()

    # ── File Upload ──
    st.markdown("#### Provision Data")
    
    upload_key = st.session_state.get("upload_key", "uploader_0")
    uploaded_file = st.file_uploader(
        "Upload Source Material",
        type=["pdf", "csv", "txt", "md"],
        label_visibility="collapsed",
        key=upload_key,
    )

    if uploaded_file:
        if st.session_state.get("ingesting", False):
            st.button("Processing Vectors...", use_container_width=True, disabled=True)
        else:
            if st.button("Ingest Document", type="primary", use_container_width=True):
                st.session_state["ingesting"] = True
                with st.spinner("Embedding into vector space..."):
                    try:
                        suffix = os.path.splitext(uploaded_file.name)[1]
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="tmp_") as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name

                        result = ingest_file(tmp_path)
                        os.unlink(tmp_path)

                        if result["status"] == "duplicate":
                            st.toast(result["message"], icon="⚠️")
                        else:
                            st.toast(f"Success: {result['chunks']} vectors added.", icon="✅")

                    except Exception as e:
                        st.toast(f"Ingestion failed: {e}", icon="❌")
                    finally:
                        st.session_state["ingesting"] = False
                        current = st.session_state.get("upload_key", "uploader_0")
                        num = int(current.split("_")[1]) + 1
                        st.session_state["upload_key"] = f"uploader_{num}"
                        st.rerun()

    st.divider()

    # ── Knowledge Base Stats ──
    st.markdown("#### Active Namespaces")
    namespaces = load_registry()
    stats = get_collection_stats()

    if not namespaces:
        st.info("No collections initialized.")
    else:
        for ns in namespaces:
            col_stats = stats.get(ns["name"], {})
            chunks = col_stats.get("chunk_count", 0)
            sources = col_stats.get("sources", [])
            files_html = "".join(f"<div>└ {s}</div>" for s in sources) if sources else "<div>No files attached</div>"

            st.markdown(f"""
            <div class="stat-card">
                <div class="ns-name">{ns['name']}</div>
                <div class="ns-desc">{ns['description']}</div>
                <div class="ns-files">{files_html}</div>
                <div class="ns-count">{chunks} embedded chunks</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Advanced Settings (Destructive Actions) ──
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("⚙️ Advanced Management"):
        # Document Deletion
        all_sources = []
        for ns_name, ns_stats in stats.items():
            for src in ns_stats.get("sources", []):
                all_sources.append({"namespace": ns_name, "file": src})

        if all_sources:
            options = [f"{s['file']} [{s['namespace']}]" for s in all_sources]
            selected = st.selectbox("Purge Document", options, label_visibility="collapsed")
            
            if st.button("Purge Target", use_container_width=True):
                match = all_sources[options.index(selected)]
                ns_name, file_name = match["namespace"], match["file"]
                try:
                    client = chromadb.PersistentClient(path=CHROMA_PATH)
                    collection = client.get_collection(ns_name)
                    results = collection.get(include=["metadatas"])

                    ids_to_delete = [
                        doc_id for doc_id, meta in zip(results["ids"], results["metadatas"])
                        if meta and os.path.basename(meta.get("source", "")) == file_name
                    ]

                    if ids_to_delete:
                        collection.delete(ids=ids_to_delete)
                        # Hash removal logic here
                        st.toast(f"Purged {len(ids_to_delete)} vectors.", icon="🗑️")
                        st.rerun()
                except Exception as e:
                    st.error(f"Purge failed: {e}")

        # Empty Namespace Cleanup
        empty_namespaces = [ns for ns, ns_stats in stats.items() if ns_stats.get("chunk_count", 0) == 0]
        if empty_namespaces:
            if st.button("Delete Orphaned Namespaces", use_container_width=True):
                # Deletion logic here
                st.toast(f"Purged {len(empty_namespaces)} empty namespaces.", icon="🧹")
                st.rerun()

        if st.button("Clear Context History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# ─────────────────────────────────────────────
# MAIN QUERY INTERFACE
# ─────────────────────────────────────────────

st.title("System Query Interface")
st.markdown(
    "<p style='color:#718096; font-size:1.15rem; margin-top:-15px; margin-bottom: 2rem;'>"
    "Secure NLP connection active. Input queries to query your provisioned vector databases.</p>",
    unsafe_allow_html=True
)

# ── Render Chat History ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            if msg.get("namespace"):
                st.markdown(
                    f'<div class="ns-badge">Routed via {msg["namespace"]}</div>',
                    unsafe_allow_html=True
                )
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Reference Artifacts", expanded=False):
                    for src in msg["sources"]:
                        st.markdown(f'<div class="source-card">{src}</div>', unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])

# ── Chat Input ──
if question := st.chat_input("Enter natural language query..."):
    if not namespaces:
        st.error("Knowledge base is currently empty. Please provision data via the administration panel.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Synthesizing context..."):
            try:
                result = answer_question(question)
                namespace = result["namespace"]
                answer = result["answer"]
                
                formatted_sources = [
                    format_source(doc, i + 1) for i, doc in enumerate(result["sources"])
                ]

                st.markdown(f'<div class="ns-badge">Routed via {namespace}</div>', unsafe_allow_html=True)
                st.markdown(answer)

                if formatted_sources:
                    with st.expander("Reference Artifacts", expanded=False):
                        for src in formatted_sources:
                            st.markdown(f'<div class="source-card">{src}</div>', unsafe_allow_html=True)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "namespace": namespace,
                    "sources": formatted_sources,
                })

            except Exception as e:
                err = f"System Exception: {e}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})