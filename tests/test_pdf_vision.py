"""Tests for Phase 4: vision-assisted PDF math ingestion fallback."""

from __future__ import annotations

import json

import fitz
import pytest

from open_referee.config import ModelRole, RoleConfig
from open_referee.ingestion.document import BlockType
from open_referee.ingestion.pdf_vision import (
    detect_mangled_math_pages,
    enhance_pdf_math_with_vision,
    page_math_corruption_score,
)
from open_referee.ingestion.readers import ingest_document
from open_referee.pipeline.orchestrator import RolePool


def test_page_math_corruption_score_distinguishes_clean_vs_mangled():
    clean = "This is a normal prose paragraph discussing experimental results in detail.\n" * 10
    assert page_math_corruption_score(clean) == 0.0

    mangled_glyphs = "Theorem 1. Let x \ufffd y = \ufffd for all n.\n"
    assert page_math_corruption_score(mangled_glyphs) > 0.0

    # Fragmented single-character subscript/fraction lines + math symbols
    fragmented = "\n".join(
        ["x", "i", "=", "a", "+", "b", "≤", "c", "k", "j", "n", "m", "∑", "f", "g"]
        + ["Normal sentence explaining the bound."] * 3
    )
    assert page_math_corruption_score(fragmented) > 0.0


@pytest.mark.asyncio
async def test_enhance_pdf_math_with_vision_appends_equation_blocks(tmp_path, test_config):
    pdf_path = tmp_path / "mangled.pdf"
    pdf = fitz.open()
    # Page 1: clean prose
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "1. Introduction\nThis paper studies widget stability cleanly.")
    # Page 2: mangled math (fragmented single-character subscript/operator lines)
    p2 = pdf.new_page()
    mangled_page = "\n".join(
        ["2. Theory", "x", "i", "=", "a", "+", "b", "<", "c", "k", "j", "n", "m", "=", "f", "g"]
    )
    p2.insert_text((72, 72), mangled_page)
    pdf.save(pdf_path)
    pdf.close()

    flagged = detect_mangled_math_pages(pdf_path)
    assert flagged == [2]

    doc = ingest_document(pdf_path, extract_figures=False)
    test_config.llm.roles[ModelRole.VISION] = RoleConfig(provider="fake", model="fake-vision")
    pool = RolePool.build(test_config, {ModelRole.VISION})
    vision = pool.providers[ModelRole.VISION]
    vision.queue(
        json.dumps(
            {"equations": [{"label": "1", "latex": r"\sum_{i=1}^n x_i \le \sqrt{n}\|x\|_2"}]}
        )
    )
    try:
        n_enhanced = await enhance_pdf_math_with_vision(pdf_path, doc, pool)
        assert n_enhanced == 1
        eq_blocks = [b for b in doc.blocks if b.type is BlockType.EQUATION and b.page == 2]
        assert len(eq_blocks) == 1
        assert r"\sum_{i=1}^n x_i" in eq_blocks[0].text
        assert any(c.call_type == "pdf_vision_math" for c in pool.ledger.calls)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_enhance_pdf_math_noop_without_vision_role(tmp_path, test_config):
    pdf_path = tmp_path / "mangled2.pdf"
    pdf = fitz.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "x \ufffd y = \ufffd")
    pdf.save(pdf_path)
    pdf.close()

    doc = ingest_document(pdf_path, extract_figures=False)
    pool = RolePool.build(test_config, {ModelRole.STRONG})
    try:
        assert await enhance_pdf_math_with_vision(pdf_path, doc, pool) == 0
    finally:
        await pool.close()
