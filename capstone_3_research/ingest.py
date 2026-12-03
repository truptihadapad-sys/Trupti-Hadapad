"""Capstone 3 (Research): Save benchmark rules to ChromaDB safely with section-aware chunking."""

from __future__ import annotations

from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent


def _chunk_markdown(text: str, source: str) -> list[tuple[str, dict]]:
    """Split markdown into section-aware chunks with source and section metadata."""
    chunks: list[tuple[str, dict]] = []
    current_section = "General"
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        body = "\n".join(buffer).strip()
        if len(body) > 10:
            contextualized = f"[{source} | {current_section}]\n{body}"
            chunks.append((contextualized, {"source": source, "section": current_section}))
        buffer.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            flush()
            current_section = line.lstrip("#").strip() or "General"
        elif not line:
            flush()
        else:
            buffer.append(line)
    flush()
    return chunks


def ingest_domain_kb(data_dir: Path | None = None, db_dir: Path | None = None) -> int:
    data_dir = data_dir or (BASE_DIR / "data")
    db_dir = db_dir or (BASE_DIR / "capstone_memory")
    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    try:
        client.delete_collection("research_specs")
    except Exception:
        pass
    col = client.get_or_create_collection("research_specs")
    docs, ids, metas = [], [], []
    for p in sorted(data_dir.glob("*.md")):
        for idx, (chunk_text, meta) in enumerate(_chunk_markdown(p.read_text(encoding="utf-8"), p.name)):
            docs.append(chunk_text)
            ids.append(f"{p.name}::sec_{idx}")
            metas.append({**meta, "chunk_index": idx})
    if docs:
        col.upsert(documents=docs, ids=ids, metadatas=metas)
    return col.count()


if __name__ == "__main__":
    print(f"Indexed {ingest_domain_kb()} research benchmark standards.")
