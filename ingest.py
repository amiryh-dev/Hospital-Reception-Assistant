"""Load the insurance and policy documents into ChromaDB (the RAG knowledge base).

Each Markdown file is split by its "## " sections. Every chunk keeps metadata:
doc_id, title, section, doc_type (insurance / policy) and source line.
Run:  python ingest.py
"""
from pathlib import Path

import chromadb

ROOT = Path(__file__).parent
DOCS = ROOT / "docs"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "hospital_docs"


def chunk_markdown(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0].lstrip("# ").strip()
    source = next((l for l in lines if l.startswith("Source:")), "Source: unknown")
    chunks, section, buf = [], None, []
    for line in lines[1:]:
        if line.startswith("## "):
            if section and buf:
                chunks.append((section, " ".join(buf).strip()))
            section, buf = line[3:].strip(), []
        elif section and line.strip():
            buf.append(line.strip())
    if section and buf:
        chunks.append((section, " ".join(buf).strip()))
    return title, source, chunks


def main():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    ids, texts, metas = [], [], []
    for doc_type in ("insurance", "policies"):
        for path in sorted((DOCS / doc_type).glob("*.md")):
            title, source, chunks = chunk_markdown(path)
            for i, (section, text) in enumerate(chunks):
                ids.append(f"{path.stem}#{i}")
                # put title + section in the embedded text so search knows the topic
                texts.append(f"{title} - {section}: {text}")
                metas.append({"doc_id": path.stem, "title": title, "section": section,
                              "doc_type": "insurance" if doc_type == "insurance" else "policy", "body": text,
                              "source": source.replace("Source: ", "")})
    col.add(ids=ids, documents=texts, metadatas=metas)
    print(f"Indexed {len(ids)} chunks from {len(set(m['doc_id'] for m in metas))} documents into {CHROMA_DIR}")


if __name__ == "__main__":
    main()
