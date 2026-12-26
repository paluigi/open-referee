"""Tests for sandboxed SymPy mechanical equation & theorem verification."""

from __future__ import annotations

import pytest

from open_referee.ingestion.artifacts import extract_theorems
from open_referee.ingestion.readers import document_from_markdown
from open_referee.pipeline.math_check import format_math_evidence_for_claim, run_math_check
from open_referee.pipeline.sandbox import check_math


def _doc(md: str):
    doc = document_from_markdown(md, source_format="md", title_hint="math-test")
    doc.theorems = extract_theorems(doc)
    return doc


# ----------------------------------------------------------- sandbox checks --


def test_check_math_identities():
    res = check_math(
        [
            {
                "kind": "identity",
                "lhs": "(x + y)**2",
                "rhs": "x**2 + 2*x*y + y**2",
                "symbols": {"x": "real", "y": "real"},
            },
            {
                "kind": "identity",
                "lhs": "sin(x)**2 + cos(x)**2",
                "rhs": "1",
                "symbols": {"x": "real"},
            },
            {
                "kind": "identity",
                "lhs": "(x + y)**2",
                "rhs": "x**2 + y**2",
                "symbols": {"x": "positive", "y": "positive"},
            },
        ]
    )
    assert res[0]["ok"] and res[0]["status"] == "verified"
    assert res[1]["ok"] and res[1]["status"] == "verified"
    assert res[2]["ok"] and res[2]["status"] == "falsified"
    assert "counterexample" in res[2]


def test_check_math_derivations():
    res = check_math(
        [
            {
                "kind": "derivation",
                "operation": "diff",
                "expr": "a*x**3 + log(x)",
                "var": "x",
                "expected": "3*a*x**2 + 1/x",
                "symbols": {"x": "positive", "a": "real"},
            },
            {
                # wrong sign on derivative (classic FOC error)
                "kind": "derivation",
                "operation": "diff",
                "expr": "exp(-beta*x)",
                "var": "x",
                "expected": "beta*exp(-beta*x)",
                "symbols": {"x": "positive", "beta": "positive"},
            },
            {
                "kind": "derivation",
                "operation": "integrate",
                "expr": "2*x",
                "var": "x",
                "expected": "x**2 + 5",
                "symbols": {"x": "real"},
            },
            {
                "kind": "derivation",
                "operation": "integrate",
                "expr": "x**2",
                "var": "x",
                "bounds": ["0", "1"],
                "expected": "1/3",
                "symbols": {"x": "real"},
            },
            {
                "kind": "derivation",
                "operation": "solve",
                "expr": "2*a*x - b",
                "var": "x",
                "expected": "b/(2*a)",
                "symbols": {"a": "positive", "b": "real", "x": "real"},
            },
            {
                "kind": "derivation",
                "operation": "series",
                "expr": "exp(x)",
                "var": "x",
                "point": "0",
                "order": 3,
                "expected": "1 + x + x**2/2",
                "symbols": {"x": "real"},
            },
        ]
    )
    assert res[0]["status"] == "verified"
    assert res[1]["status"] == "falsified"
    assert res[2]["status"] == "verified"
    assert res[3]["status"] == "verified"
    assert res[4]["status"] == "verified"
    assert res[5]["status"] == "verified"


def test_check_math_inequalities():
    res = check_math(
        [
            {
                # manifestly true: (x - y)^2 >= 0 -> x^2 + y^2 >= 2xy
                "kind": "inequality",
                "lhs": "2*x*y",
                "rhs": "x**2 + y**2",
                "relation": "<=",
                "symbols": {"x": "real", "y": "real"},
            },
            {
                # false inequality on (0, 1): p^2 >= p fails for all p in (0, 1)
                "kind": "inequality",
                "lhs": "p**2",
                "rhs": "p",
                "relation": ">=",
                "symbols": {"p": {"assumptions": ["unit"]}},
            },
            {
                # true under constraint x > y > 0: 1/x < 1/y
                "kind": "inequality",
                "lhs": "1/x",
                "rhs": "1/y",
                "relation": "<",
                "symbols": {"x": "positive", "y": "positive"},
                "constraints": ["x - y > 0"],
            },
        ]
    )
    assert res[0]["status"] in ("verified", "no_counterexample_found")
    assert res[1]["status"] == "falsified"
    ce = res[1]["counterexample"]
    assert 0.0 < ce["subs"]["p"] < 1.0
    assert ce["lhs_val"] < ce["rhs_val"]
    assert res[2]["status"] in ("verified", "no_counterexample_found")


def test_check_math_matrices():
    res = check_math(
        [
            {
                "kind": "matrix",
                "operation": "det",
                "A": [["a", "b"], ["c", "d"]],
                "expected": "a*d - b*c",
                "symbols": {"a": "real", "b": "real", "c": "real", "d": "real"},
            },
            {
                "kind": "matrix",
                "operation": "det",
                "A": [["a", "b"], ["c", "d"]],
                "expected": "a*d + b*c",  # wrong sign
                "symbols": {"a": "real", "b": "real", "c": "real", "d": "real"},
            },
            {
                "kind": "matrix",
                "operation": "eigenvals",
                "A": [["2", "0"], ["0", "5"]],
                "expected": ["2", "5"],
            },
        ]
    )
    assert res[0]["status"] == "verified"
    assert res[1]["status"] == "falsified"
    assert res[2]["status"] == "verified"


def test_check_math_rejects_injection():
    res = check_math(
        [
            {
                "kind": "identity",
                "lhs": "__import__('os').system('echo pwn')",
                "rhs": "0",
            },
            {
                "kind": "identity",
                "lhs": "x",
                "rhs": "x",
                "symbols": {"bad;name": "real"},
            },
        ]
    )
    assert all(not r["ok"] and r["status"] == "error" for r in res)
    assert "rejected" in res[0]["error"]
    assert "rejected" in res[1]["error"]


# ----------------------------------------------------------- hybrid pipeline --


class _FakePool:
    def __init__(self, extract: dict, verify: dict | None = None):
        self.extract = extract
        self.verify = verify
        self.calls: list[str] = []

    async def complete_json(self, role, system, user, call_type="other", **kw):
        self.calls.append(call_type)
        if call_type == "math_check_extract":
            return self.extract
        if call_type == "math_check_verify":
            assert self.verify is not None, "unexpected verify call"
            return self.verify
        raise AssertionError(f"unexpected call_type {call_type}")


class _FakePipeline:
    def plan_knobs(self):
        from open_referee.pipeline.budget import PlanKnobs

        return PlanKnobs(math_check=True)

    def budget_allows(self, ct):
        return True


@pytest.mark.asyncio
async def test_run_math_check_confirms_falsified_and_skips_verified():
    doc = _doc(
        "# Paper\n\n## 2 Theory\n\n"
        "Theorem 1. For all p in (0, 1), p^2 >= p and (x + y)^2 = x^2 + 2xy + y^2.\n\n"
        "Proof. Direct calculation. QED.\n"
    )
    extract = {
        "checks": [
            {
                "label": "Theorem 1 identity",
                "kind": "identity",
                "lhs": "(x + y)**2",
                "rhs": "x**2 + 2*x*y + y**2",
                "symbols": {"x": "real", "y": "real"},
                "quote": "(x + y)^2 = x^2 + 2xy + y^2",
                "section": "2 Theory",
            },
            {
                "label": "Theorem 1 bound",
                "kind": "inequality",
                "lhs": "p**2",
                "rhs": "p",
                "relation": ">=",
                "symbols": {"p": {"assumptions": ["unit"]}},
                "quote": "For all p in (0, 1), p^2 >= p",
                "section": "2 Theory",
            },
        ]
    }
    verify = {
        "confirmed": True,
        "title": "Theorem 1 inequality is reversed on (0, 1)",
        "message": "For p in (0, 1), p^2 < p; SymPy falsified p^2 >= p.",
        "severity": 0.85,
    }
    pool = _FakePool(extract, verify)
    findings, records = await run_math_check(_FakePipeline(), pool, doc, None)
    assert len(records) == 2
    assert records[0]["status"] == "verified"
    assert records[1]["status"] == "falsified"
    assert len(findings) == 1
    assert findings[0].check == "math-symbolic"
    assert findings[0].to_dict()["provenance"] == "symbolic-check"
    # verify LLM called ONLY once (for the falsified check, not the verified one)
    assert pool.calls == ["math_check_extract", "math_check_verify"]


def test_format_math_evidence_for_claim():
    records = [
        {
            "label": "Theorem 1 bound",
            "kind": "inequality",
            "section": "2 Theory",
            "quote": "For all p in (0, 1), p^2 >= p",
            "status": "falsified",
            "counterexample": {"subs": {"p": 0.5}, "lhs_val": 0.25, "rhs_val": 0.5},
        }
    ]
    math_claim = {
        "type": "theorem_proof",
        "section": "2 Theory",
        "anchor": "Theorem 1 bound",
        "components": {"statement": "p^2 >= p"},
    }
    non_math_claim = {
        "type": "citation_claim",
        "section": "2 Theory",
        "anchor": "Smith (2020)",
        "components": {"claim": "Smith proved it"},
    }
    notes = format_math_evidence_for_claim(math_claim, records)
    assert "FALSIFIED" in notes and "counterexample" in notes
    assert format_math_evidence_for_claim(non_math_claim, records) == ""
