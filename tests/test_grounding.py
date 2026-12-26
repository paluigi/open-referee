"""Tests for Phase 1: current-date injection & search-grounded critique validation."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from open_referee.config import Config, ModelRole
from open_referee.literature.context import LiteratureItem
from open_referee.literature.search import SearchHit
from open_referee.pipeline.grounding import extract_grounding_queries, ground_critiques
from open_referee.pipeline.orchestrator import RolePool


def test_extract_grounding_queries_selects_external_claims_and_skips_paper_refs():
    refs = "Smith, J. (2020). Already cited in the paper."
    comments = [
        {
            "title": "Internal algebra typo",
            "message": "Equation (3) drops a factor of 2.",
            "category": "math",
            "score": 0.5,
        },
        {
            "title": "Cites existing ref",
            "message": "As discussed by Smith (2020), the bound is loose.",
            "category": "clarity",
            "score": 0.3,
        },
        {
            "title": "Claims unverified external paper",
            "message": "This was already proved by Phantom (2024) in a different setting.",
            "category": "math",
            "score": 0.8,
        },
        {
            "title": "Novelty overstated",
            "message": "Prior work on sparse sketching already achieves O(k log n).",
            "category": "novelty",
            "score": 0.7,
        },
        {
            "title": "Mentions external arXiv ID",
            "message": "See arXiv:2505.11855 for the same benchmark.",
            "category": "evidence",
            "score": 0.5,
        },
    ]
    queries = extract_grounding_queries(comments, references_text=refs)
    indices = [q["index"] for q in queries]
    assert indices == [3, 4, 5]
    assert queries[0]["citation"] == "Phantom (2024)"
    assert queries[2]["citation"] == "arXiv:2505.11855"


@pytest.mark.asyncio
async def test_ground_critiques_noop_when_no_backends_configured():
    cfg = Config()  # no search keys, no crossref email
    comments = [{"title": "Novelty gap", "message": "See Doe (2024).", "category": "novelty"}]
    out = await ground_critiques(comments, cfg)
    assert out == ""


@pytest.mark.asyncio
async def test_ground_critiques_formats_web_and_crossref_evidence():
    class FakeRouter:
        async def search(self, query: str, limit: int = 3):
            if "Phantom" in query:
                return []
            return [
                SearchHit(
                    title="Sparse Sketching Revisited",
                    url="https://example.org/sketch",
                    snippet="Achieves O(k log n) space.",
                    engine="tavily",
                )
            ]

    class FakeCrossref:
        async def lookup(self, title: str):
            if "Phantom" in title:
                return LiteratureItem(
                    source="crossref",
                    title="Real Paper Title",
                    authors=["A. Author"],
                    year=2024,
                    doi="10.1000/xyz",
                )
            return None

    cfg = Config()
    comments = [
        {
            "title": "Claims Phantom result",
            "message": "Already proved in Phantom (2024).",
            "category": "math",
            "score": 0.8,
        },
        {
            "title": "Sparse sketching novelty",
            "message": "Prior work achieves O(k log n).",
            "category": "novelty",
            "score": 0.7,
        },
    ]
    block = await ground_critiques(
        comments, cfg, router=FakeRouter(), crossref=FakeCrossref()  # type: ignore[arg-type]
    )
    assert "External grounding evidence" in block
    assert "[crossref] Real Paper Title" in block
    assert "[web] Sparse Sketching Revisited" in block


@pytest.mark.asyncio
async def test_role_pool_injects_current_date(test_config):
    pool = RolePool.build(test_config, {ModelRole.STRONG})
    strong = pool.providers[ModelRole.STRONG]
    strong.queue('{"ok": true}')
    today = datetime.now(UTC).date().isoformat()
    try:
        out = await pool.complete_json(ModelRole.STRONG, "You are a referee.", "Check this.")
        assert out == {"ok": True}
        sys_msg = strong.calls[0][0].content
        assert f"Current date: {today}" in sys_msg
        assert "You are a referee." in sys_msg
    finally:
        await pool.close()
