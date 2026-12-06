"""Tools used by the agents.

1. patient_lookup(patient_id)  -> read-only SQL tool (minimum necessary fields only)
2. search_documents(query, doc_type) -> ChromaDB vector search (naive RAG)
"""
import re
import sqlite3
from datetime import date
from pathlib import Path

import chromadb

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


def _get_collection():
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


def search_documents(query: str, doc_type: str, k: int = 3) -> list:
    """Vector search in ChromaDB, filtered by doc_type ('insurance' or 'policy')."""
    res = _get_collection().query(query_texts=[query], n_results=k, where={"doc_type": doc_type})
    hits = []
    for cid, text, meta, dist in zip(res["ids"][0], res["documents"][0],
                                     res["metadatas"][0], res["distances"][0]):
        hits.append({"chunk_id": cid, "text": text, "score": round(1 - dist, 3), **meta})
    return hits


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
