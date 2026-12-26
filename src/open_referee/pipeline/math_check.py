"""Hybrid symbolic equation & theorem verification: LLM extracts structured
SymPy tasks (identities, calculus derivations/FOCs, inequalities, small matrix
identities) -> sandboxed SymPy + mpmath mechanically checks or falsifies them ->
strong-model gate confirms only real mathematical errors.

Cost model: one ``math_check_extract`` (small) call per run plus one
``math_check_verify`` (strong) call per falsified check — the symbolic and
counterexample search middle step is free.
"""

from __future__ import annotations

import json
import logging
import re

from open_referee.config import Config, ModelRole
from open_referee.ingestion import build_definitions_pack
from open_referee.ingestion.document import BlockType, Document
from open_referee.pipeline import prompts_checkers
from open_referee.pipeline.checkers import CheckFinding
from open_referee.pipeline.orchestrator import RolePool
from open_referee.pipeline.sandbox import check_math

logger = logging.getLogger(__name__)

MAX_MATH_EXCERPT_CHARS = 18_000
MAX_CONFIRMED_VERIFY_CALLS = 8
_MATH_HINT_RE = re.compile(r"(=|\\frac|\\sum|\\int|\\partial|\\le|\\ge|<=|>=|\^|sqrt|log|exp)")


async def run_math_check(
    pipeline,
    pool: RolePool,
    doc: Document,
    cfg: Config,
    *,
    section_filter=None,
) -> tuple[list[CheckFinding], list[dict]]:
    """Extract -> sandbox check_math -> confirm falsified checks.

    Returns ``(confirmed_findings, all_check_records)`` so verified/falsified
    outcomes can also be injected as mechanical evidence into claim workers.
    """
    excerpt = _math_excerpt(doc, section_filter=section_filter)
    if not excerpt:
        return [], []
    if not pipeline.budget_allows("math_check_extract"):
        return [], []
    from open_referee.pipeline.budget import call_max_tokens

    out_level = str(getattr(pipeline.plan_knobs(), "output_budget", "default"))
    try:
        res = await pool.complete_json(
            ModelRole.SMALL,
            prompts_checkers.MATH_CHECK_EXTRACT_SYSTEM,
            prompts_checkers.MATH_CHECK_EXTRACT_USER.format(title=doc.title, excerpt=excerpt),
            call_type="math_check_extract",
            max_tokens=call_max_tokens("math_check_extract", out_level),
        )
    except Exception as e:
        logger.warning("math check extraction failed: %s", e)
        return [], []

    raw_checks = [c for c in (res.get("checks") or []) if isinstance(c, dict)]
    if not raw_checks:
        return [], []

    results = check_math(raw_checks)
    records: list[dict] = []
    findings: list[CheckFinding] = []
    verified_calls = 0

    for task, result in zip(raw_checks, results, strict=False):
        status = result.get("status", "error")
        rec = {
            "label": str(task.get("label", ""))[:120],
            "kind": str(task.get("kind", "")),
            "section": str(task.get("section", ""))[:120],
            "quote": str(task.get("quote", ""))[:240],
            "status": status,
            "method": result.get("method"),
            "counterexample": result.get("counterexample"),
            "computed": result.get("computed"),
            "symbolic_diff": result.get("symbolic_diff"),
        }
        records.append(rec)
        if status != "falsified":
            continue
        if verified_calls >= MAX_CONFIRMED_VERIFY_CALLS:
            continue
        verified_calls += 1
        finding = await _confirm_falsification(pipeline, pool, task, result)
        if finding is not None:
            rec["confirmed"] = True
            findings.append(finding)
        else:
            rec["confirmed"] = False

    if findings:
        h = getattr(pool, "harness", None)
        if h is not None:
            try:
                h.note_yield(
                    "math_check_verify",
                    len(findings),
                    max(f.severity for f in findings),
                )
            except (TypeError, ValueError):
                pass
    return findings, records


async def _confirm_falsification(
    pipeline, pool: RolePool, task: dict, result: dict
) -> CheckFinding | None:
    if not pipeline.budget_allows("math_check_verify"):
        return None
    from open_referee.pipeline.budget import call_max_tokens

    out_level = str(getattr(pipeline.plan_knobs(), "output_budget", "default"))
    section = str(task.get("section", ""))[:120] or None
    task_summary = {k: v for k, v in task.items() if k not in ("quote", "section")}
    try:
        verdict = await pool.complete_json(
            ModelRole.STRONG,
            prompts_checkers.MATH_CHECK_VERIFY_SYSTEM,
            prompts_checkers.MATH_CHECK_VERIFY_USER.format(
                label=str(task.get("label", "equation"))[:120],
                kind=str(task.get("kind", "")),
                task_json=json.dumps(task_summary)[:2000],
                result_json=json.dumps(result)[:1500],
                quote=str(task.get("quote", ""))[:400],
                section=section or "",
            ),
            call_type="math_check_verify",
            max_tokens=call_max_tokens("math_check_verify", out_level),
            section=section,
        )
    except Exception as e:
        logger.warning("math check confirmation failed for %s: %s", task.get("label"), e)
        return None
    if not verdict.get("confirmed"):
        return None
    try:
        severity = min(0.95, max(0.4, float(verdict.get("severity", 0.8))))
    except (TypeError, ValueError):
        severity = 0.8
    default_title = f"Symbolic check falsified {task.get('label', 'equation')}"
    return CheckFinding(
        check="math-symbolic",
        title=str(verdict.get("title", default_title))[:140],
        message=str(verdict.get("message", "SymPy falsified the claimed mathematical step.")),
        quote=str(task.get("quote", ""))[:240],
        section=section,
        category="math",
        severity=severity,
        meta={
            "label": str(task.get("label", ""))[:120],
            "kind": str(task.get("kind", "")),
            "result": result,
        },
    )


def _math_excerpt(doc: Document, *, section_filter=None) -> str:
    """Collect theorem environments (with definitions) and equation blocks."""
    parts: list[str] = []

    def _block_allowed(block_id: str | None) -> bool:
        if section_filter is None or not block_id:
            return True
        for b in doc.blocks:
            if b.id == block_id:
                sec = b.section_path[0] if b.section_path else ""
                return section_filter(sec)
        return True

    for env in doc.theorems:
        if not _block_allowed(env.statement_block_id):
            continue
        chunk = f"[{env.label or env.kind}]\n{env.statement[:2000]}"
        if env.proof:
            chunk += f"\n\nProof:\n{env.proof[:2500]}"
        defs = build_definitions_pack(doc, env)
        if defs and defs != "(no definitions matched)":
            chunk += f"\n\nDefinitions:\n{defs[:1200]}"
        parts.append(chunk)

    for i, b in enumerate(doc.blocks):
        if section_filter is not None:
            sec = b.section_path[0] if b.section_path else ""
            if not section_filter(sec):
                continue
        if b.type is BlockType.EQUATION:
            ctx_before = doc.blocks[i - 1].text[:300] if i > 0 else ""
            ctx_after = doc.blocks[i + 1].text[:300] if i + 1 < len(doc.blocks) else ""
            sec_label = f" [{b.section_path[0]}]" if b.section_path else ""
            parts.append(
                f"[Equation{sec_label}]\n{ctx_before}\n{b.text}\n{ctx_after}".strip()
            )
        elif (
            b.type in (BlockType.PARAGRAPH, BlockType.ABSTRACT)
            and len(parts) < 25
            and len(_MATH_HINT_RE.findall(b.text)) >= 3
        ):
            sec_label = f" [{b.section_path[0]}]" if b.section_path else ""
            parts.append(f"[Math passage{sec_label}]\n{b.text[:1200]}")

    return "\n\n---\n\n".join(parts)[:MAX_MATH_EXCERPT_CHARS]


def format_math_evidence_for_claim(claim: dict, math_records: list[dict]) -> str:
    """Format matching SymPy check outcomes for injection into equation/theorem
    claim verification prompts."""
    if not math_records:
        return ""
    ctype = str(claim.get("type", "")).lower()
    if ctype not in ("equation", "theorem_proof"):
        return ""
    claim_text = (
        str(claim.get("anchor", ""))
        + " "
        + str(claim.get("section", ""))
        + " "
        + json.dumps(claim.get("components", {}))
    ).lower()
    matched: list[str] = []
    for rec in math_records:
        status = rec.get("status")
        if status not in ("verified", "falsified"):
            continue
        label = (rec.get("label") or "").lower()
        quote = (rec.get("quote") or "").lower()[:60]
        sec = (rec.get("section") or "").lower()
        if (
            (label and label in claim_text)
            or (quote and len(quote) >= 12 and quote in claim_text)
            or (sec and sec == str(claim.get("section", "")).lower())
        ):
            detail = f"- [{status.upper()}] {rec.get('label') or rec.get('kind')}"
            if rec.get("counterexample"):
                detail += f" — counterexample: {json.dumps(rec['counterexample'])}"
            elif rec.get("computed"):
                detail += f" — SymPy computed: {rec['computed']}"
            matched.append(detail)
    if not matched:
        return ""
    return (
        "\n\n## Mechanical verification notes (SymPy)\n"
        "The following symbolic/numerical checks were run in a SymPy sandbox "
        "(treat VERIFIED items as algebraically sound unless assumptions differ; "
        "inspect FALSIFIED counterexamples carefully):\n"
        + "\n".join(matched[:6])
    )
