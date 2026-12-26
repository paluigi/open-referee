"""Search-grounded critique validation (pre-validator fact-check).

Before the final validator pass, inspects candidate review comments for
external assertions introduced by the AI referee itself (claimed prior work,
named theorems/papers not in the manuscript's bibliography, novelty objections,
DOIs / arXiv IDs) and looks them up via SearchRouter / Crossref so the
validator can drop or downgrade hallucinated critiques.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from open_referee.config import Config
from open_referee.literature.crossref import CrossrefClient
from open_referee.literature.search import SearchRouter

logger = logging.getLogger(__name__)

MAX_GROUNDING_QUERIES = 8

_EXT_CITE_RE = re.compile(
    r"\b([A-Z][A-Za-z'\-]+(?:\s+(?:and|&|et al\.?)\s+[A-Z][A-Za-z'\-]+)?\s*\(\d{4}[a-z]?\))"
)
_ARXIV_RE = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.I)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;)\]]+)\b")
_PRIOR_WORK_RE = re.compile(
    r"\b(already\s+(?:known|proved|shown|established)|prior\s+work|"
    r"earlier\s+(?:paper|work|study)|well[- ]known\s+(?:result|theorem)|"
    r"missing\s+(?:key\s+)?(?:citation|reference))\b",
    re.I,
)


def extract_grounding_queries(
    comments: list[dict[str, Any]],
    references_text: str | None = None,
    *,
    max_queries: int = MAX_GROUNDING_QUERIES,
) -> list[dict[str, Any]]:
    """Select candidate comments that assert external facts/citations and build
    concise search queries for live grounding.

    Returns ``[{"index": i, "title": str, "query": str, "citation": str | None}]``.
    """
    refs_lower = (references_text or "").lower()
    out: list[dict[str, Any]] = []
    seen_queries: set[str] = set()

    for idx, c in enumerate(comments, 1):
        if len(out) >= max_queries:
            break
        if not isinstance(c, dict):
            continue
        title = str(c.get("title") or "").strip()
        msg = str(c.get("message") or "").strip()
        cat = str(c.get("category") or "").strip().lower()
        try:
            score = float(c.get("score", 0.0) or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        blob = f"{title} {msg}"

        query: str | None = None
        citation: str | None = None

        # 1. Explicit arXiv ID or DOI introduced in the comment
        m_arxiv = _ARXIV_RE.search(blob)
        m_doi = _DOI_RE.search(blob)
        if m_doi and m_doi.group(1).lower() not in refs_lower:
            citation = m_doi.group(1)
            query = citation
        elif m_arxiv and m_arxiv.group(1).lower() not in refs_lower:
            citation = f"arXiv:{m_arxiv.group(1)}"
            query = citation
        else:
            # 2. Author (Year) citation mentioned by the referee that is not in the paper's refs
            for mc in _EXT_CITE_RE.finditer(blob):
                cand = mc.group(1).strip()
                author_tok = cand.split()[0].lower()
                year_m = re.search(r"\d{4}", cand)
                year_tok = year_m.group(0) if year_m else ""
                if (
                    author_tok
                    and year_tok
                    and not (author_tok in refs_lower and year_tok in refs_lower)
                ):
                    citation = cand
                    query = f"{cand} {title[:80]}".strip()
                    break

        # 3. Novelty / references / high-severity prior-work objections
        if query is None and (
            cat in ("novelty", "references", "reference")
            or (score >= 0.6 and _PRIOR_WORK_RE.search(blob))
        ):
            if title:
                query = title[:120]

        if not query:
            continue
        norm_q = re.sub(r"\s+", " ", query).strip().lower()
        if norm_q in seen_queries:
            continue
        seen_queries.add(norm_q)
        out.append({"index": idx, "title": title[:120], "query": query, "citation": citation})

    return out


async def ground_critiques(
    comments: list[dict[str, Any]],
    cfg: Config,
    *,
    references_text: str | None = None,
    max_queries: int = MAX_GROUNDING_QUERIES,
    router: SearchRouter | None = None,
    crossref: CrossrefClient | None = None,
) -> str:
    """Run live web/Crossref grounding on external assertions in candidate
    comments and return a compact markdown evidence block for the validator.

    Returns ``""`` when no comments need grounding or no search/Crossref
    backend is configured. Never raises.
    """
    queries = extract_grounding_queries(
        comments, references_text=references_text, max_queries=max_queries
    )
    if not queries:
        return ""

    has_search = router is not None or bool(cfg.search.enabled_engines())
    has_crossref = crossref is not None or bool(cfg.crossref.resolved_email())
    if not has_search and not has_crossref:
        return ""

    own_router = router is None and has_search
    own_crossref = crossref is None and has_crossref
    active_router = SearchRouter(cfg.search) if own_router else router
    active_crossref = CrossrefClient(cfg.crossref) if own_crossref else crossref

    lines: list[str] = []
    try:
        for item in queries:
            q = item["query"]
            snippets: list[str] = []
            if active_router is not None:
                try:
                    hits = await active_router.search(q, limit=3)
                    for h in hits[:3]:
                        snip = re.sub(r"\s+", " ", (h.snippet or "")).strip()[:200]
                        snippets.append(f"  - [web] {h.title[:100]} ({h.url}): {snip}")
                except Exception as e:  # noqa: BLE001
                    logger.warning("critique grounding web search failed for %r: %s", q, e)
            if not snippets and active_crossref is not None:
                try:
                    cr_item = await active_crossref.lookup(item.get("citation") or q)
                    if cr_item is not None:
                        auth = ", ".join(cr_item.authors[:3])
                        snippets.append(
                            f"  - [crossref] {cr_item.title[:100]} ({auth}, {cr_item.year}, "
                            f"doi:{cr_item.doi or 'n/a'})"
                        )
                except Exception as e:  # noqa: BLE001
                    logger.warning("critique grounding crossref lookup failed for %r: %s", q, e)

            header = f'- Comment #{item["index"]} ("{item["title"]}") — query: "{q}"'
            if snippets:
                lines.append(header + "\n" + "\n".join(snippets))
            else:
                lines.append(header + "\n  - [no matching record found in live search/Crossref]")
    finally:
        if own_router and active_router is not None:
            await active_router.close()
        if own_crossref and active_crossref is not None:
            await active_crossref.close()

    if not lines:
        return ""
    return (
        "\n\n## External grounding evidence (live search / Crossref)\n"
        "Use the records below to verify external citations, theorems, or prior-work "
        "claims made BY the draft comments above. Drop or downgrade any comment whose "
        "external claim is contradicted or unsupported:\n" + "\n".join(lines)
    )
