"""Vision-assisted PDF math transcription fallback.

PDF text extraction (pymupdf) frequently mangles displayed equations when math
fonts lack ToUnicode CMaps or split fractions/subscripts across isolated
single-character lines. This module detects affected PDF pages deterministically
and uses the configured ``vision`` role to transcribe displayed equations into
clean LaTeX blocks without disturbing existing prose anchors.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from open_referee.config import ModelRole
from open_referee.ingestion.document import Block, BlockType, Document
from open_referee.providers.adapters import encode_image_bytes, extract_json
from open_referee.providers.base import ChatMessage

logger = logging.getLogger(__name__)

MAX_VISION_MATH_PAGES = 8
_MANGLED_CHAR_RE = re.compile(r"[\ufffd\x00\ue000-\uf8ff]")
_MATH_SYM_RE = re.compile(r"[=≤≥<>±∞∑∏∫∂∇∈∉∀∃√≈≠∝→←⇒⇔λμσθαβγδ]")

PDF_MATH_TRANSCRIBE_SYSTEM = """\
You are a precision LaTeX math transcriber. You receive an image of one page \
from an academic PDF whose plain-text extraction mangled its equations. \
Transcribe ONLY the displayed mathematical equations, numbered formulas, and \
key inline theorem inequalities on this page into clean, faithful LaTeX.

Rules:
- Preserve exact symbols, subscripts, superscripts, limits, and equation numbers.
- Do not paraphrase prose or invent symbols not visible on the page.
- Return STRICT JSON: {"equations": [{"label": "optional eq number or empty", \
"latex": "clean LaTeX expression without $$ delimiters"}]}
If the page has no displayed equations, return {"equations": []}."""


def page_math_corruption_score(text: str) -> float:
    """Heuristic score (> 0 when a PDF page shows math-extraction mangling)."""
    if not text or not text.strip():
        return 0.0
    mangled_chars = len(_MANGLED_CHAR_RE.findall(text))
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    short_lines = sum(1 for ln in lines if 1 <= len(ln) <= 2 and not ln.isdigit())
    short_ratio = short_lines / len(lines)
    math_syms = len(_MATH_SYM_RE.findall(text))

    score = 0.0
    if mangled_chars >= 2:
        score += mangled_chars * 2.0
    if short_lines >= 10 and short_ratio >= 0.16 and (math_syms >= 3 or mangled_chars >= 1):
        score += short_lines * short_ratio * 2.0
    return score


def detect_mangled_math_pages(
    pdf_path: str | Path, *, max_pages: int = MAX_VISION_MATH_PAGES
) -> list[int]:
    """Return 1-based page numbers with suspected PDF math-extraction mangling,
    ordered worst-first and capped at ``max_pages``."""
    import fitz  # pymupdf

    scored: list[tuple[float, int]] = []
    doc = fitz.open(pdf_path)
    try:
        for pno in range(len(doc)):
            txt = doc[pno].get_text("text")
            sc = page_math_corruption_score(txt)
            if sc > 0:
                scored.append((sc, pno + 1))
    finally:
        doc.close()
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [pno for _, pno in scored[:max_pages]]


def _render_pdf_page_png(pdf_path: str | Path, page_1based: int, dpi: int = 150) -> str:
    import fitz  # pymupdf

    doc = fitz.open(pdf_path)
    try:
        page = doc[page_1based - 1]
        pix = page.get_pixmap(dpi=dpi)
        return encode_image_bytes(pix.tobytes("png"), mime="image/png")
    finally:
        doc.close()


async def enhance_pdf_math_with_vision(
    pdf_path: str | Path,
    doc: Document,
    pool: Any,
    *,
    max_pages: int = MAX_VISION_MATH_PAGES,
) -> int:
    """Transcribe mangled math pages with the vision role and append clean
    ``BlockType.EQUATION`` blocks to ``doc``. Returns count of enhanced pages."""
    if doc.source_format != "pdf":
        return 0
    providers = getattr(pool, "providers", {})
    if ModelRole.VISION not in providers:
        return 0

    flagged = detect_mangled_math_pages(pdf_path, max_pages=max_pages)
    if not flagged:
        return 0

    vision = providers[ModelRole.VISION]
    spec = pool.specs[ModelRole.VISION]
    enhanced = 0

    for pno in flagged:
        try:
            await pool.ledger.check_budget(spec, 4000, 1500)
        except Exception:  # noqa: BLE001 - respect budget cap gracefully
            break
        try:
            img_url = _render_pdf_page_png(pdf_path, pno)
            messages = [
                ChatMessage(role="system", content=PDF_MATH_TRANSCRIBE_SYSTEM),
                ChatMessage(
                    role="user",
                    content=f"Transcribe displayed mathematical equations from page {pno}.",
                    images=[img_url],
                ),
            ]
            resp = await vision.complete(messages, json_mode=True)
            rec = await pool.ledger.record(spec, "vision", resp, call_type="pdf_vision_math")
            if getattr(pool, "harness", None) is not None:
                pool.harness.note_record(rec)
            parsed = extract_json(resp.text)
            eqs = parsed.get("equations", []) if isinstance(parsed, dict) else []
        except Exception as e:  # noqa: BLE001
            logger.warning("vision math transcription failed on page %d: %s", pno, e)
            continue

        added_any = False
        # Find section_path of existing blocks on this page for clean anchoring
        page_sec: list[str] = []
        for b in doc.blocks:
            if b.page == pno and b.section_path:
                page_sec = list(b.section_path)
                break

        for eq in eqs:
            if not isinstance(eq, dict):
                continue
            latex = str(eq.get("latex") or "").strip()
            if not latex:
                continue
            label = str(eq.get("label") or "").strip()
            tag = (
                f"  ({label})"
                if label and not label.startswith("(")
                else (f"  {label}" if label else "")
            )
            idx = len(doc.blocks)
            doc.blocks.append(
                Block(
                    id=f"b{idx:05d}",
                    type=BlockType.EQUATION,
                    text=f"$$\n{latex}{tag}\n$$",
                    section_path=page_sec,
                    order=idx,
                    page=pno,
                )
            )
            added_any = True
        if added_any:
            enhanced += 1

    return enhanced
