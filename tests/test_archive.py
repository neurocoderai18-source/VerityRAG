"""Audit archived measurements without loading weights or starting a server."""

import pytest
from benchmark import load, OUT, data
from src.metrics import calibrate
from src.generation import ask


def test_frozen_thresholds():
    cuts = load(OUT / "thresholds.json")
    rankings = load(OUT / "retrieval.json")
    for ds in "AB":
        rows = [
            r
            for r in rankings
            if r["dataset"] == ds and r["split"] == "dev" and r["method"] == "E"
        ]
        assert calibrate(rows) == cuts[ds]


def test_paired_coverage_and_citations():
    rows = load(OUT / "answers.json")
    retrieval = {
        (r["id"], r["method"]): r
        for r in load(OUT / "retrieval.json")
        if r["size"] == 256
    }
    keys = {(r["id"], r["method"]) for r in rows}
    expected = {
        (q["id"], m)
        for ds in "AB"
        for q in data(ds, "labels")
        for m in ("ABCDEFG" if ds == "A" else "ABCDEFGH")
    }
    assert len(keys) == len(rows) and keys == expected
    for r in rows:
        m = r["method"]
        hit = retrieval.get((r["id"], "E" if m == "F" else m), {})
        assert set(r["citations"]) <= set(hit.get("ids", []))
        assert r["total_ms"] == pytest.approx(
            sum(r[k] for k in ("retrieval_ms", "rerank_ms", "generation_ms"))
        )


def test_summary():
    answers = load(OUT / "answers.json")
    for row in load(OUT / "summary.json"):
        group = [
            a
            for a in answers
            if a["split"] == "final"
            and a["dataset"] == row["dataset"]
            and a["method"] == row["method"]
        ]
        assert len(group) == row["n"]
        for col in ("em", "f1", "total_ms", "unsupported", "classification"):
            assert row[col] == pytest.approx(sum(a[col] for a in group) / len(group))


def test_live_conflict_lookup():
    class Fake:
        chunks = [
            dict(title="Tree", section="loss", id=v, version=v, text="default = " + v)
            for v in ["1", "2"]
        ]

        def search(self, *args):
            return self.chunks[:1], dict(retrieval_ms=0)

    result = ask(Fake(), "Tree loss?")
    assert result["citations"] == ["1", "2"] and len(result["passages"]) == 2
