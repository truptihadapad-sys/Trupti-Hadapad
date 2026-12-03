"""Capstone 3 (Research): Sandboxed paper benchmark, RAG, Pareto, and BibTeX tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb


def _resolve_sandboxed(workdir: Path, rel_path: str) -> Path:
    """Resolve a path inside workdir, raising PermissionError on workspace escape."""
    root = workdir.resolve()
    target = (workdir / rel_path).resolve()
    if target != root and root not in target.parents:
        raise PermissionError("Path escapes workspace.")
    return target


def _is_valid_number(value: object) -> bool:
    """Return True iff value is a finite int/float (excluding bool, NaN, Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return not (math.isnan(fval) or math.isinf(fval))


def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        target = _resolve_sandboxed(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict:
    try:
        target = _resolve_sandboxed(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or "paper_id" not in row:
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            vals = [row.get("latency_ms", 0), row.get("f1_score", 0)]
            if any(not _is_valid_number(v) for v in vals):
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "NaN_or_non_numeric"})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_standards(workdir: Path, query_text: str, n_results: int = 5) -> dict:
    try:
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        k = max(1, min(n_results, col.count()))
        res = col.query(
            query_texts=[query_text],
            n_results=k,
            include=["documents", "distances", "metadatas"],
        )
        hits = []
        docs = res["documents"][0]
        dists = res["distances"][0]
        metas = res.get("metadatas", [[]])[0] or [{} for _ in docs]
        for doc, dist, meta in zip(docs, dists, metas):
            hits.append(
                {
                    "text": doc,
                    "distance": round(float(dist), 4),
                    "source": (meta or {}).get("source", "unknown"),
                    "section": (meta or {}).get("section", "General"),
                }
            )
        return {"ok": True, "hits": hits}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        target = _resolve_sandboxed(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def find_pareto_frontier(workdir: Path, records: list[dict]) -> dict:
    """Return non-dominated papers optimizing lower latency_ms and higher f1_score."""
    try:
        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected list of paper records."}
        valid, quarantined = [], []
        for idx, row in enumerate(records):
            if not isinstance(row, dict) or "paper_id" not in row:
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            lat, f1 = row.get("latency_ms"), row.get("f1_score")
            if not (_is_valid_number(lat) and _is_valid_number(f1)):
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "NaN_or_non_numeric"})
                continue
            valid.append(row)

        frontier = []
        for cand in valid:
            c_lat, c_f1 = float(cand["latency_ms"]), float(cand["f1_score"])
            dominated = any(
                float(other["latency_ms"]) <= c_lat
                and float(other["f1_score"]) >= c_f1
                and (float(other["latency_ms"]) < c_lat or float(other["f1_score"]) > c_f1)
                for other in valid
                if other is not cand
            )
            if not dominated:
                frontier.append(cand)

        frontier.sort(key=lambda r: float(r["latency_ms"]))
        return {
            "ok": True,
            "pareto_frontier": frontier,
            "dominated_count": len(valid) - len(frontier),
            "quarantined": quarantined,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def export_bibtex_summary(workdir: Path, qualified_records: list[dict], filepath: str = "out/references.bib") -> dict:
    """Generate clean BibTeX citation entries inside out/ with strict path sandboxing."""
    try:
        if not isinstance(qualified_records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected list of qualified paper records."}
        target = _resolve_sandboxed(workdir, filepath)
        out_root = (workdir / "out").resolve()
        if target != out_root and out_root not in target.parents:
            return {"ok": False, "error": "PermissionError", "detail": "BibTeX export must be inside out/."}

        entries = []
        for rec in qualified_records:
            if not isinstance(rec, dict) or "paper_id" not in rec:
                continue
            cite_key = str(rec["paper_id"]).replace("-", "_")
            title = rec.get("title", "Untitled Edge AI Study")
            authors = rec.get("authors", "Unknown Authors")
            year = rec.get("year", 2025)
            venue = rec.get("venue", "ECE Benchmark Proceedings")
            entries.append(
                f"@inproceedings{{{cite_key},\n"
                f"  title = {{{title}}},\n"
                f"  author = {{{authors}}},\n"
                f"  year = {{{year}}},\n"
                f"  booktitle = {{{venue}}}\n"
                f"}}"
            )
        content = "\n\n".join(entries) + ("\n" if entries else "")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "filepath": filepath,
            "entries_written": len(entries),
            "bytes_written": len(content.encode("utf-8")),
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "find_pareto_frontier": find_pareto_frontier,
    "export_bibtex_summary": export_bibtex_summary,
}
