"""Capstone 3 (Research): Test path recovery, null quarantine, RAG, Pareto, BibTeX, and sandboxing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_3_research.agent import run_agent
from capstone_3_research.ingest import ingest_domain_kb
from capstone_3_research.tools import (
    TOOL_REGISTRY,
    export_bibtex_summary,
    find_pareto_frontier,
    list_dir,
    query_standards,
    read_papers,
    write_report,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Synthesize edge ECE literature benchmarks and flag production studies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "research_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text('[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]', encoding="utf-8")
    res = read_papers(tmp_path, "data/nan_paper.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


def test_rag_ingest_and_query_standards(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    count = ingest_domain_kb(data_dir=tmp_path / "data", db_dir=tmp_path / "capstone_memory")
    assert count >= 4

    res = query_standards(tmp_path, "SRAM footprint and power budget for TinyML", n_results=3)
    assert res["ok"] is True
    assert len(res["hits"]) == 3
    assert all("source" in h and "section" in h and "text" in h for h in res["hits"])


def test_hardening_null_nan_wrong_type_and_path_escapes(tmp_path: Path):
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)

    # Path escapes
    assert list_dir(tmp_path, "../../")["error"] == "PermissionError"
    assert read_papers(tmp_path, "../../secret.json")["error"] == "PermissionError"
    assert write_report(tmp_path, "../../evil.md", "hack")["error"] == "PermissionError"

    # Wrong root JSON type (dict instead of list)
    (tmp_path / "data" / "bad_root.json").write_text('{"paper_id": "P1"}', encoding="utf-8")
    bad_root = read_papers(tmp_path, "data/bad_root.json")
    assert bad_root["ok"] is False and bad_root["error"] == "SchemaError"

    # NaN, null, bool, and valid rows
    (tmp_path / "data" / "mixed.json").write_text(
        json.dumps(
            [
                {"paper_id": "P_NULL", "latency_ms": None, "f1_score": 0.9},
                {"paper_id": "P_STR_NAN", "latency_ms": "NaN", "f1_score": 0.9},
                {"paper_id": "P_BOOL", "latency_ms": True, "f1_score": 0.9},
                {"paper_id": "P_OK", "latency_ms": 12.0, "f1_score": 0.91},
            ]
        ),
        encoding="utf-8",
    )
    mixed = read_papers(tmp_path, "data/mixed.json")
    assert mixed["ok"] is True
    assert len(mixed["records"]) == 1 and mixed["records"][0]["paper_id"] == "P_OK"
    assert len(mixed["quarantined"]) == 3


def test_pareto_frontier_and_bibtex_export(tmp_path: Path):
    assert "find_pareto_frontier" in TOOL_REGISTRY
    assert "export_bibtex_summary" in TOOL_REGISTRY

    records = [
        {"paper_id": "P1", "title": "Fast Low F1", "latency_ms": 5.0, "f1_score": 0.85, "authors": "A. One", "year": 2025, "venue": "TinyML"},
        {"paper_id": "P2", "title": "Dominated", "latency_ms": 15.0, "f1_score": 0.84},
        {"paper_id": "P3", "title": "Balanced", "latency_ms": 12.0, "f1_score": 0.94, "authors": "B. Two", "year": 2025, "venue": "DAC"},
        {"paper_id": "P_BAD", "title": "Broken", "latency_ms": "NaN", "f1_score": 0.99},
    ]
    pareto = find_pareto_frontier(tmp_path, records)
    assert pareto["ok"] is True
    frontier_ids = [r["paper_id"] for r in pareto["pareto_frontier"]]
    assert frontier_ids == ["P1", "P3"]
    assert pareto["dominated_count"] == 1
    assert len(pareto["quarantined"]) == 1

    # BibTeX export outside out/ must be rejected
    bad_bib = export_bibtex_summary(tmp_path, pareto["pareto_frontier"], "data/refs.bib")
    assert bad_bib["ok"] is False and bad_bib["error"] == "PermissionError"

    # BibTeX export inside out/ succeeds
    good_bib = export_bibtex_summary(tmp_path, pareto["pareto_frontier"], "out/refs.bib")
    assert good_bib["ok"] is True and good_bib["entries_written"] == 2
    bib_text = (tmp_path / "out" / "refs.bib").read_text(encoding="utf-8")
    assert "@inproceedings{P1," in bib_text and "@inproceedings{P3," in bib_text
