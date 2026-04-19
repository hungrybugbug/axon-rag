import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

load_dotenv()

REGISTRY_FILE = "db_registry.txt"
FALLBACK_NAMESPACE = "ai_research"

def load_registry() -> str:
    if not os.path.exists(REGISTRY_FILE):
        print(f"[Router] Warning: {REGISTRY_FILE} not found. Using fallback.")
        return f"[Namespace: {FALLBACK_NAMESPACE}] - General documents."
    with open(REGISTRY_FILE, "r") as f:
        content = f.read().strip()
    if not content:
        return f"[Namespace: {FALLBACK_NAMESPACE}] - General documents."
    return content

def route_query(user_query: str) -> str:
    registry = load_registry()

    prompt_template = PromptTemplate(
        input_variables=["user_query", "available_databases"],
        template="""You are a Query Router for a RAG system. Think step by step before deciding.

User query: {user_query}

Available Databases:
{available_databases}

Step 1 - Identify the academic domain of this question:
- Is it about law, legal cases, courts, constitutions, rights? → legal
- Is it about AI, ML, neural networks, transformers, reasoning? → ai  
- Is it about stocks, revenue, earnings, company finances? → financial
- Is it about politics, governments, international relations? → political
- Could it be a story or case USED IN a legal/academic context? → still legal

Step 2 - Match that domain to the closest namespace description above.

Step 3 - Output ONLY the exact namespace name. Nothing else.

Namespace:"""
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    chain = prompt_template | llm
    result = chain.invoke({
        "user_query": user_query,
        "available_databases": registry
    })

    namespace = result.content.strip()

    # strip common LLM formatting mistakes
    # handles: "Namespace: financial_reports", "namespace:financial_reports",
    #          "`financial_reports`", "financial_reports." etc.
    if ":" in namespace:
        namespace = namespace.split(":")[-1]   # take everything after the colon

    namespace = (
        namespace
        .lower()
        .strip()
        .replace(" ", "_")
        .strip(".,;:'\"` ")
    )

    # validate it actually exists in registry
    valid_namespaces = []
    for line in registry.split("\n"):
        if line.startswith("[Namespace:"):
            name = line.split("[Namespace:")[1].split("]")[0].strip()
            valid_namespaces.append(name)

    if namespace not in valid_namespaces:
        print(f"[Router] Warning: '{namespace}' not in registry. "
              f"Valid: {valid_namespaces}. Falling back to '{valid_namespaces[0]}'")
        namespace = valid_namespaces[0]

    print(f"[Router] Query routed to: '{namespace}'")
    return namespace