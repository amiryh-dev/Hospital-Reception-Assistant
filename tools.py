"""Tools used by the agents (LangChain tools over SQLite and ChromaDB).

1. patient_lookup(patient_id)        -> read-only SQL tool (minimum necessary fields only)
2. search_documents(query, doc_type) -> ChromaDB vector search (naive RAG) through the LangChain
                                        Chroma vector store (langchain-chroma)
LangChain tool objects used by the LangGraph agents (graph.py):
   patient_lookup_tool, insurance_search_tool, policy_search_tool  (+ get_retriever() for a retriever)
"""
import re
import sqlite3
import threading
from datetime import date
from pathlib import Path

import chromadb
from langchain_core.tools import tool

ROOT = Path(__file__).parent
DB_PATH = ROOT / "data" / "hospital.db"
CHROMA_DIR = ROOT / "chroma_db"
TODAY = date(2026, 11, 20)  # fixed "today" so the demo is repeatable

PATIENT_ID_RE = re.compile(r"\bP-?(\d{4})\b", re.IGNORECASE)


def find_patient_id(text: str):
    m = PATIENT_ID_RE.search(text)
    return f"P-{m.group(1)}" if m else None


def patient_lookup(patient_id: str) -> dict:
    """Return ONLY the coverage facts reception needs. No name, address, phone or birth date.

    Uses one fixed, parameterised, read-only query (no free SQL from the LLM).
    """
    conn = sqlite3.connect(DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)
    row = conn.execute(
        """SELECT c.coverage_type, c.card_expiry, c.insurer,
                  (SELECT MAX(visit_date) FROM encounter e WHERE e.patient_id = c.patient_id)
           FROM coverage c WHERE c.patient_id = ?""", (patient_id,)).fetchone()
    conn.close()
    if not row:
        return {"patient_id": patient_id, "found": False}
    ctype, expiry, insurer, last_visit = row
    if expiry is None:
        status = "no card"
    elif date.fromisoformat(expiry) < TODAY:
        status = "expired"
    else:
        status = "valid"
    return {"patient_id": patient_id, "found": True, "coverage_type": ctype,
            "card_status": status, "card_expiry": expiry, "insurer": insurer,
            "last_visit": last_visit}


_collection = None
_lock = threading.RLock()  # LangGraph runs the two RAG workers in parallel threads: open ChromaDB only once


def _get_collection():
    with _lock:
        return _open_collection()


def _open_collection():
    global _collection
    if _collection is None:
        try:
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            _collection = client.get_collection("hospital_docs")
        except Exception as e:  # first start on a fresh server (e.g. Streamlit Cloud) or another chromadb version
            print(f"[tools] ChromaDB collection not usable ({type(e).__name__}); rebuilding with ingest.py")
            import ingest
            ingest.main()
            _collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection("hospital_docs")
    return _collection


def ensure_patient_db():
    """Create the synthetic patient database if it is missing (first start on a fresh server)."""
    if not DB_PATH.exists():
        import subprocess
        import sys
        subprocess.run([sys.executable, str(ROOT / "data" / "generate_patients.py")], check=True)


_vectorstore = None


def get_vectorstore():
    """LangChain Chroma vector store over the existing "hospital_docs" collection.
    No LangChain embedding object is passed, so queries use the collection's own embedding function
    (Chroma default all-MiniLM-L6-v2), exactly the one ingest.py used to index the chunks."""
    global _vectorstore
    with _lock:
        if _vectorstore is None:
            from langchain_chroma import Chroma
            _get_collection()  # make sure the collection exists (rebuilds it on a fresh server)
            _vectorstore = Chroma(client=chromadb.PersistentClient(path=str(CHROMA_DIR)),
                                  collection_name="hospital_docs")
    return _vectorstore


def get_retriever(doc_type: str, k: int = 3):
    """LangChain retriever filtered by doc_type ('insurance' or 'policy')."""
    return get_vectorstore().as_retriever(search_kwargs={"k": k, "filter": {"doc_type": doc_type}})


def search_documents(query: str, doc_type: str, k: int = 3) -> list:
    """Vector search in ChromaDB (LangChain Chroma store), filtered by doc_type ('insurance' or 'policy').
    score = cosine similarity = 1 - cosine distance."""
    hits = []
    for doc, dist in get_vectorstore().similarity_search_with_score(query, k=k, filter={"doc_type": doc_type}):
        hits.append({"chunk_id": doc.id, "text": doc.page_content, "score": round(1 - dist, 3), **doc.metadata})
    return hits


# --------------------------------------------------------------------------- LangChain tools
@tool
def patient_lookup_tool(patient_id: str) -> dict:
    """Return the coverage type, card status and card expiry for a hospital patient ID such as P-1017.
    Never returns name, address, phone, birth date or health card number."""
    pid = find_patient_id(patient_id)
    return patient_lookup(pid) if pid else {"patient_id": patient_id, "found": False}


@tool
def insurance_search_tool(query: str, k: int = 2) -> list:
    """Search the Ontario insurance rules (OHIP, UHIP, IFHP, uninsured services) in ChromaDB."""
    return search_documents(query, "insurance", k=k)


@tool
def policy_search_tool(query: str, k: int = 2) -> list:
    """Search the hospital reception policies (deposits, rooms, registration, PHIPA privacy) in ChromaDB."""
    return search_documents(query, "policy", k=k)


def load_patient_pii_values() -> set:
    """Used ONLY by the Reflection privacy check: values that must never appear in an answer."""
    conn = sqlite3.connect(DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)
    vals = set()
    for row in conn.execute("SELECT first_name||' '||last_name, phone, address, postal_code, birth_date FROM patient"):
        vals.update(v for v in row if v)
    for (card,) in conn.execute("SELECT health_card_number FROM coverage WHERE health_card_number IS NOT NULL"):
        vals.add(card)
    conn.close()
    return vals
