import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from router import route_query
import chromadb

load_dotenv()

CHROMA_PATH = "chroma_db"
REGISTRY_FILE = "db_registry.txt"


def load_registry_namespaces() -> list:
    """Parse all namespaces from the registry file."""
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
    """
    Query ChromaDB directly to get document counts
    and source file names per collection.
    """
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    existing = [c.name for c in client.list_collections()]
    stats = {}

    for col_name in existing:
        try:
            collection = client.get_collection(col_name)
            count = collection.count()
            # fetch metadata to extract unique source file names
            results = collection.get(include=["metadatas"])
            sources = set()
            for meta in results["metadatas"]:
                if meta and "source" in meta:
                    # show just filename not full path
                    sources.add(os.path.basename(meta["source"]))
            stats[col_name] = {
                "chunk_count": count,
                "sources": sorted(sources) if sources else ["(no source metadata)"]
            }
        except Exception as e:
            stats[col_name] = {"chunk_count": 0, "sources": [], "error": str(e)}

    return stats


def print_system_status():
    """Print a dynamic summary of what's loaded in the system."""
    print("\n" + "=" * 60)
    print("  Asymmetric RAG System — Phase 3")
    print("=" * 60)

    namespaces = load_registry_namespaces()
    stats = get_collection_stats()

    if not namespaces:
        print("  No namespaces registered yet. Run ingestion_agent.py first.")
    else:
        print(f"  Active namespaces: {len(namespaces)}\n")
        for ns in namespaces:
            name = ns["name"]
            col_stats = stats.get(name, {})
            chunk_count = col_stats.get("chunk_count", 0)
            sources = col_stats.get("sources", [])

            print(f"  [{name}]")
            print(f"    Description : {ns['description']}")
            print(f"    Chunks      : {chunk_count}")
            if sources:
                print(f"    Files       :")
                for src in sources:
                    print(f"                  - {src}")
            print()

    print("=" * 60)
    print("  Type your question below. Type 'quit' to exit.")
    print("=" * 60 + "\n")


def build_qa_chain(collection_name: str):
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
    )

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6}
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are a helpful assistant. Use ONLY the context below to answer.
If the answer is not in the context, say "I don't have that information."

Context:
{context}

Question: {question}

Answer:"""
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt_template},
        return_source_documents=True,
    )
    return chain


def format_source(doc, index: int) -> str:
    """Cleanly format a source document reference."""
    meta = doc.metadata
    source = os.path.basename(meta.get("source", "unknown"))
    preview = doc.page_content[:90].replace("\n", " ").strip()

    # determine location label based on available metadata
    if "page" in meta:
        location = f"page {meta['page']}"
    elif "row_index" in meta:
        location = f"row {meta['row_index']}"
    else:
        location = "chunk"

    return f"  {index}. [{source}] ({location}): {preview}..."


def main():
    print_system_status()

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye.")
            break
        if not question:
            continue

        # route
        collection = route_query(question)

        # build chain for correct collection
        chain = build_qa_chain(collection)

        # get answer
        result = chain.invoke({"query": question})
        print(f"\nAnswer: {result['result']}")

        print("\n[Sources used:]")
        for i, doc in enumerate(result["source_documents"], 1):
            print(format_source(doc, i))
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()