"""Tests for per-section budget tracking, cost preview, and focused review mode."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from open_referee.config import (
    Config,
    LLMConfig,
    ModelRole,
    ProviderConfig,
    ProviderType,
    RoleConfig,
    save_config,
)
from open_referee.ingestion.readers import document_from_markdown
from open_referee.pipeline.budget import (
    PRESET_KNOBS,
    BudgetHarness,
    DocumentStats,
    section_matches,
)
from open_referee.pipeline.orchestrator import ReviewPipeline
from open_referee.pipeline.state import RunState
from open_referee.providers.base import LLMResponse, ModelSpec, Usage
from open_referee.providers.usage import CallRecord, UsageLedger
from open_referee.report.models import PlanSummary, ReviewReport
from open_referee.report.render import render_markdown
from open_referee.server.app import create_app

MULTI_SEC_MD = (
    "# Multi-Section Paper\n\n"
    "## 1 Introduction\n\n"
    + "Introduction prose explaining the background. " * 30
    + "\n\n## 2 Methods\n\n"
    + "Detailed methodology and estimator derivation. " * 40
    + "\n\n## 3 Results\n\n"
    + "Empirical results and robustness checks. " * 35
    + "\n\n## 30 Appendix\n\n"
    + "Supplementary appendix material. " * 20
)


# --------------------------------------------------------- section matching --


def test_section_matches_boundary_safe():
    assert section_matches("3 Results", ["3"])
    assert section_matches("3. Results", ["3"])
    assert section_matches("3.1 Main Findings", ["3"])
    assert not section_matches("30 Appendix", ["3"])
    assert not section_matches("13 Results", ["3"])
    # sub-section selection must NOT match parent section
    assert section_matches("3.1 Main Findings", ["3.1"])
    assert not section_matches("3 Results", ["3.1"])
    # title match ignoring numbering
    assert section_matches("2 Methods", ["Methods"])
    assert section_matches("2. Methods", ["2 Methods"])
    assert not section_matches("3 Results", ["Methods"])
    # empty / None matches everything
    assert section_matches("1 Introduction", [])
    assert section_matches("1 Introduction", None)


# ------------------------------------------------ per-section budget tracking --


@pytest.mark.asyncio
async def test_ledger_and_harness_track_exact_section_costs():
    spec = ModelSpec(provider_name="openrouter", provider_type="openai_compatible", model="m")
    pricing = {"openrouter/m": {"input_per_mtok": 10.0, "output_per_mtok": 20.0}}
    ledger = UsageLedger(100.0, pricing)
    resp = LLMResponse(text="{}", usage=Usage(input_tokens=100_000, output_tokens=50_000))
    # 100k * 10/1M + 50k * 20/1M = $2.00 per call
    await ledger.record(spec, "strong", resp, call_type="triage")
    await ledger.record(spec, "strong", resp, call_type="section_challenger", section="2 Methods")
    await ledger.record(spec, "strong", resp, call_type="claim_verify", section="2 Methods")
    await ledger.record(spec, "small", resp, call_type="lens_section", section="3 Results")

    by_sec = ledger.by_section()
    assert by_sec["Global / whole-paper"]["calls"] == 1
    assert by_sec["Global / whole-paper"]["cost_usd"] == pytest.approx(2.0)
    assert by_sec["2 Methods"]["calls"] == 2
    assert by_sec["2 Methods"]["cost_usd"] == pytest.approx(4.0)
    assert by_sec["3 Results"]["calls"] == 1
    assert by_sec["3 Results"]["cost_usd"] == pytest.approx(2.0)

    # round-trip through JSON preserves section attribution
    restored = [CallRecord.model_validate(c.model_dump(mode="json")) for c in ledger.calls]
    assert [c.section for c in restored] == [None, "2 Methods", "2 Methods", "3 Results"]

    harness = BudgetHarness(
        Config(),
        ledger,
        {ModelRole.STRONG: spec, ModelRole.SMALL: spec},
        budget_usd=50.0,
        auto=True,
    )
    st = harness.status()
    assert st["by_section"]["2 Methods"]["cost_usd"] == pytest.approx(4.0)
    assert st["by_section"]["Global / whole-paper"]["cost_usd"] == pytest.approx(2.0)


def test_focused_doc_stats_and_section_estimates_scale_down():
    doc = document_from_markdown(MULTI_SEC_MD, source_format="md", title_hint="multi")
    full_stats = DocumentStats.from_doc(doc)
    focused_stats = DocumentStats.from_doc(doc, focused_sections=["2 Methods"])
    assert full_stats.n_sections >= 4
    assert focused_stats.n_sections == 1
    assert focused_stats.chars < full_stats.chars

    spec = ModelSpec(provider_name="openrouter", provider_type="openai_compatible", model="m")
    pricing = {"openrouter/m": {"input_per_mtok": 3.0, "output_per_mtok": 15.0}}

    h_full = BudgetHarness(
        Config(),
        UsageLedger(100.0, pricing),
        {ModelRole.STRONG: spec, ModelRole.SMALL: spec},
        100.0,
        True,
    )
    h_full.stats = full_stats
    h_foc = BudgetHarness(
        Config(),
        UsageLedger(100.0, pricing),
        {ModelRole.STRONG: spec, ModelRole.SMALL: spec},
        100.0,
        True,
    )
    h_foc.stats = focused_stats

    est_full = h_full.preset_estimates()
    est_foc = h_foc.preset_estimates()
    assert est_foc["standard"] < est_full["standard"]

    sec_prev = h_full.estimate_by_section(
        PRESET_KNOBS["standard"], doc, focused_sections=["2 Methods"]
    )
    assert sec_prev["global_est_usd"] > 0
    by_title = {s["title"]: s for s in sec_prev["sections"]}
    assert by_title["2 Methods"]["selected"] is True
    assert by_title["2 Methods"]["est_cost_usd"] > 0
    assert by_title["3 Results"]["selected"] is False
    assert by_title["3 Results"]["est_cost_usd"] == 0.0


# --------------------------------------------------- focused pipeline logic --


def test_pipeline_filters_sections_and_claims_for_focus():
    doc = document_from_markdown(MULTI_SEC_MD, source_format="md", title_hint="multi")
    pipe = ReviewPipeline(Config(), focused_sections=["2 Methods"])
    secs = pipe._reviewable_sections(doc)
    assert [t for t, _ in secs] == ["2 Methods"]

    claims = [
        {"id": "cl001", "section": "1 Introduction", "anchor": "Introduction prose"},
        {"id": "cl002", "section": "2 Methods", "anchor": "Detailed methodology"},
        {"id": "cl003", "section": "", "anchor": "Detailed methodology and estimator derivation."},
        {"id": "cl004", "section": "30 Appendix", "anchor": "Supplementary appendix"},
    ]
    kept = pipe._filter_claims_for_focus(doc, claims)
    assert [c["id"] for c in kept] == ["cl002", "cl003"]


def test_report_markdown_renders_focused_scope_and_section_costs():
    report = ReviewReport(
        run_id="r1",
        paper_title="Focused Paper",
        focused_sections=["2 Methods", "3 Results"],
        plan_summary=PlanSummary(
            mode="standard",
            budget_usd=10.0,
            spent_usd=1.25,
            section_costs={"2 Methods": 0.75, "Global / whole-paper": 0.50},
        ),
    )
    md = render_markdown(report)
    assert "Focused review scope — 2 Methods, 3 Results" in md
    assert "### Spend by section" in md
    assert "| 2 Methods | $0.7500 |" in md


# ------------------------------------------------------------ server routes --


@pytest.fixture
def priced_client(tmp_path, monkeypatch):
    import open_referee.pipeline.state as state_mod
    import open_referee.server.app as app_mod

    monkeypatch.setattr(app_mod, "DEFAULT_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(app_mod, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(state_mod, "_runs_dir", lambda: tmp_path / "runs")
    cfg = Config(
        llm=LLMConfig(
            providers={
                "fake": ProviderConfig(type=ProviderType.FAKE),
            },
            roles={
                ModelRole.STRONG: RoleConfig(provider="fake", model="s"),
                ModelRole.SMALL: RoleConfig(provider="fake", model="m"),
            },
            pricing={
                "fake/s": {"input_per_mtok": 3.0, "output_per_mtok": 15.0},
                "fake/m": {"input_per_mtok": 0.5, "output_per_mtok": 2.0},
            },
        )
    )
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)
    app = create_app()
    app.state.config_path = cfg_path
    return TestClient(app), tmp_path


def test_estimate_endpoint_returns_sections_and_respects_focus(priced_client):
    client, _ = priced_client
    r_full = client.post(
        "/api/estimate",
        files={"paper": ("paper.md", MULTI_SEC_MD.encode(), "text/markdown")},
    )
    assert r_full.status_code == 200
    d_full = r_full.json()
    assert d_full["ok"] is True
    assert len(d_full["sections"]) >= 4
    assert "global_est_usd" in d_full

    r_foc = client.post(
        "/api/estimate",
        files={"paper": ("paper.md", MULTI_SEC_MD.encode(), "text/markdown")},
        data={"focused_sections": ["2 Methods"]},
    )
    assert r_foc.status_code == 200
    d_foc = r_foc.json()
    assert d_foc["estimates_usd"]["standard"] < d_full["estimates_usd"]["standard"]


def test_run_budget_endpoint_serves_persisted_section_breakdown(priced_client):
    client, tmp_path = priced_client
    assert client.get("/api/reviews/nonexistent/budget").status_code == 404

    st = RunState(
        run_id="bud01",
        paper_path="p.md",
        status="completed",
        budget_usd=10.0,
        ledger_calls=[
            CallRecord(
                role="strong",
                provider="fake",
                model="s",
                input_tokens=1000,
                output_tokens=500,
                estimated_cost_usd=0.25,
                call_type="section_challenger",
                section="2 Methods",
            ).model_dump(mode="json"),
            CallRecord(
                role="strong",
                provider="fake",
                model="s",
                input_tokens=1000,
                output_tokens=500,
                estimated_cost_usd=0.10,
                call_type="triage",
            ).model_dump(mode="json"),
        ],
    )
    st.save(runs_dir=tmp_path / "runs")
    r = client.get("/api/reviews/bud01/budget")
    assert r.status_code == 200
    body = r.json()
    assert body["actual_usd"] == pytest.approx(0.35)
    assert body["by_section"]["2 Methods"]["cost_usd"] == pytest.approx(0.25)
    assert body["by_section"]["Global / whole-paper"]["cost_usd"] == pytest.approx(0.10)
