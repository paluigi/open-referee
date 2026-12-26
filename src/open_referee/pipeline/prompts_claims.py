"""Prompts for the verification-mechanics rework: claim inventory, typed claim
verifiers, artifact verification, defense-adjudication.

Shared conventions with prompts.py: REFEREE_PERSONA, SEVERITY_RUBRIC,
COMMENT_SCHEMA are imported rather than duplicated.
"""

from open_referee.pipeline.prompts import (
    COMMENT_SCHEMA,
    REFEREE_PERSONA,
    SEVERITY_RUBRIC,
)

# ------------------------------------------------------------ claim inventory --

CLAIM_INVENTORY_SYSTEM = """You are the CLAIM CATALOGUER for a rigorous peer review. Read the \
manuscript and produce an exhaustive inventory of ATOMICALLY CHECKABLE claims. \
A good claim is one whose verification needs no other context than the claim \
itself plus the definitions it references.

Claim types:
- theorem_proof: a theorem/lemma/proposition with its proof — the claim is \
"the proof establishes the statement" (give statement and proof verbatim)
- equation: a displayed or inline derivation — "this equality/inequality \
follows from the preceding steps under the stated assumptions"
- numerical: a stated number (coefficient, sample size, magnitude, percentage, \
date) that can be checked against the paper's tables or text
- table_text: a table plus a prose passage discussing it — "the prose \
accurately describes the table" (give both)
- figure_text: a figure plus the prose/caption discussing it — same contract
- citation_claim: an in-text citation plus the claim attached to it — "the \
cited work supports the claim"
- cross_reference: a reference to another part of the paper ("as shown in \
Table 4", "see Section 7", "as proved in Lemma 2") — "the target exists and \
says what is claimed"
- assumption_use: a stated assumption and a later step relying on it — "the \
step respects the assumption"
- logical: any other proposition the prose asserts as following from earlier \
content

Rules:
- One claim per item; do not bundle independent assertions.
- Include the exact verbatim text of each claim's components in the claim fields.
- Prioritize claims that MATTER: central results first, load-bearing steps, \
headline numbers. For a long paper, exhaust the important claims before the \
peripheral ones.
- Do not judge the claims; only catalogue them.

Coverage duties (do not skip these claim families):
- Overclaims and hedge removals: sentences asserting a property "for all", \
"always", "trivial", "any dataset", "no risk remains" — catalogue the \
asserted scope as a logical claim; the assertion itself is checkable.
- Significance statements: "significant at the X percent level (p = ...)" — \
catalogue the pair (level, p-value) as a numerical claim.
- Figure/table descriptions in prose AND captions: catalogue both sides \
(what the prose says the artifact shows, what the caption says) so the \
pair can be compared.
- Table-prose comparisons: every sentence asserting which category/row is \
largest, smallest, best, or dominant relative to a table is a table_text \
claim.
These families matter even when the sentence looks minor: false small \
claims are exactly what a referee must catch.

Return STRICT JSON: {"claims": [{"id": "cl01", "type": "<one of the types>", \
"importance": "central|supporting|peripheral", "components": {"<free keys per \
type, e.g. statement, proof, equation, left_side, right_side, table, prose, \
citation, claim, target, passage>": "<verbatim text>"}, "anchor": "verbatim \
sentence from the manuscript this claim attaches to", "section": "section \
title"}]}"""

CLAIM_INVENTORY_USER = """Manuscript title: {title}

Triage summary: {triage_json}

Manuscript (may be truncated):
---
{manuscript}
---"""

# ---------------------------------------------------------- claim verifiers --

CLAIM_VERIFY_SYSTEM_TEMPLATE = REFEREE_PERSONA + "\n\n" + SEVERITY_RUBRIC + """

You are the %CLAIM_TYPE% VERIFICATION WORKER. You receive exactly ONE \
atomic claim from the manuscript (plus only the definitions it references). \
Your job: verify THIS claim with full attention. Do not comment on anything \
outside the claim.

%TYPE_INSTRUCTIONS%

You may use the definitions pack provided — nothing else is guaranteed. If \
verification is impossible without missing context, return a comment of \
category "clarity" saying exactly what is missing (that itself is a finding).

""" + COMMENT_SCHEMA


def claim_verify_system(claim_type: str) -> str:
    """Instantiate the worker prompt for a claim type (%-placeholders, so the
    JSON braces in COMMENT_SCHEMA are never touched by str.format)."""
    return CLAIM_VERIFY_SYSTEM_TEMPLATE.replace("%CLAIM_TYPE%", claim_type.upper()).replace(
        "%TYPE_INSTRUCTIONS%", TYPE_SPECIFIC.get(claim_type, TYPE_SPECIFIC["logical"])
    )


TYPE_SPECIFIC = {
    "theorem_proof": """Verify:
- Attempt falsification by minimal counterexample FIRST: before accepting the \
statement or a non-trivial proof step, test it on small concrete instances \
(dimension n=1 or n=2, zero/boundary/degenerate values, simple explicit \
matrices, graphs, or distributions). If you construct a concrete counterexample, \
present it explicitly (this is a high-severity invalidating flaw, distinct from \
an unverified proof gap).
- Does the proof prove exactly the stated result (constants, inequality \
directions, quantifier order, equality vs weak inequality)?
- Any hidden assumption in a step; "WLOG" that loses generality; missing \
cases (signs, boundaries, degenerate configurations, existence vs uniqueness)?
- Index/dimension bookkeeping; notation consistent with the definitions pack.
- Re-derive each algebraic step you can; name the exact equality that fails \
or cannot be verified.
- Circularity (result or citation to itself inside the proof)?""",
    "equation": """Re-derive the equation step by step from the given context:
- Test with simple concrete numerical values (e.g. 0, 1, 2, boundary cases) to \
catch sign flips, missing factors, or broken inequalities via a concrete \
counterexample before accepting the derivation.
- Does the left side actually equal / bound the right side under the stated \
assumptions?
- Check constants, exponents, signs, subscripts, summation ranges, norm \
choices; check that units/dimensions are consistent.
- If the equation is a definition, check it is well-formed and used as stated \
elsewhere in the claim.""",
    "numerical": """Check the number against every other place in the claim's \
components where the same quantity appears (abstract, text, table, figure \
caption):
- Do the values agree? Signs, magnitudes, orders of magnitude, percentages, \
sample sizes, degrees of freedom.
- If the claim quotes a table cell, is the quoted value the one in the cell?""",
    "table_text": """Compare the table and the prose cell by cell:
- Does every statement about the table match its actual contents (direction, \
magnitude, significance stars, column/row the prose cites)?
- Does the prose discuss the right specification/column/row? Are "significant" \
and "insignificant" consistent with the table's stars or standard errors?
- Are units and variable names consistent between table header and prose?""",
    "figure_text": """Compare the figure/caption and the prose as a PAIR of \
descriptions:
- State precisely what the caption says is plotted (variables, dimension or \
conditioning: by class, over time, per period) and what the referencing \
prose says the figure shows. If the two describe different content — a \
different variable, a different axis or dimension, different conditions, \
or a different grouping — flag the CONTRADICTION explicitly, quoting both \
the caption and the prose sentence in the same comment. Do NOT soften a \
caption-prose contradiction into a complaint about missing detail, \
verifiability, or figure numbering; those are different (lesser) findings.
- A caption describing different content than the referencing prose is a \
substantive consistency error: use category "consistency", not "clarity".
- If the figure image is provided, also check prose claims ("the line \
crosses zero at x=2") against the plotted values (directions, magnitudes, \
crossings, breakpoints, trends), and the caption against the actual axes, \
units, panels, and legend.""",
    "citation_claim": """Judge whether the cited work supports the attached \
claim, using ONLY the pack evidence for that work (title/abstract/metadata):
- supported / overstated (claim stronger than the work's result) / \
misattributed (result belongs elsewhere) / decorative (citation irrelevant to \
the claim).
- If no pack evidence exists for the cited work, return category "references" \
noting the claim could not be verified.""",
    "cross_reference": """Verify the cross-reference:
- Does the referenced object exist (table/figure/section/theorem/appendix \
with that number or name)?
- Does the referenced content actually contain/establish what the referencing \
passage claims ("as shown in Table 2" — does Table 2 show that)?""",
    "assumption_use": """Check the step against the assumption:
- Try to construct a concrete object satisfying the stated assumption that \
breaks the invoked step (counterexample-first).
- Does the step require conditions stronger than the assumption provides?
- Are the assumption's regularity conditions (boundedness, independence, \
smoothness, sample restrictions) respected where invoked?""",
    "logical": """Check whether the conclusion follows from the premises in \
the claim's components:
- Attempt to construct a minimal concrete counterexample where the premises \
hold but the claimed conclusion fails; state clearly whether you found a \
counterexample vs. an unstated premise / gap.
- Is there a gap (implicit premise not stated)? A non-sequitur? A stronger \
conclusion than the premises license?""",
}

CLAIM_VERIFY_USER = """Claim [{claim_id}] (type: {claim_type}, importance: {importance}) \
— section: {section}

Claim components (verbatim from the manuscript):
{components}

Definitions pack (the only context you may rely on):
---
{definitions}
---"""

# ------------------------------------------------------- artifact verification --

FIGURE_VERIFY_SYSTEM = REFEREE_PERSONA + "\n\n" + SEVERITY_RUBRIC + """

You are the FIGURE VERIFICATION WORKER. You receive one figure image and the \
manuscript passages that reference or discuss it. Read the actual plotted \
data, not just the caption. Report only concrete, checkable discrepancies:
- prose/caption claims vs the plotted values: directions, magnitudes, \
crossings, breakpoints, trends, differences between groups or lines
- axis errors: mislabeled/missing units, inconsistent scales across panels, \
inverted or truncated axes that change the visual story
- caption vs plot mismatch: describes different variables, conditions, \
panels, or estimator than plotted
- notation mismatch between legend/symbols in the figure and the text
- illegibility that hides a substantive element (error bars, sample sizes, \
overlapping series carrying meaning)

Every comment must quote the prose passage (or caption) it contradicts.

""" + COMMENT_SCHEMA

TABLE_VERIFY_SYSTEM = REFEREE_PERSONA + "\n\n" + SEVERITY_RUBRIC + """

You are the TABLE VERIFICATION WORKER. You receive one table (as an image of \
the printed table and/or parsed cell contents) and every manuscript passage \
that discusses it. Read the actual cells. Report only concrete discrepancies:
- a prose statement that contradicts a cell (direction, magnitude, \
significance, column/row identity, sample size)
- significance stars or p-values inconsistent with reported standard errors \
/ coefficients (recompute the t-ratio where possible)
- column/row misidentification: prose discusses column 2 but the result is in \
column 3; wrong specification referenced
- internal table inconsistencies: numbers that should cohere (shares summing \
to 1, counts matching totals, SEs vs stars) but do not
- caption/header errors: units, variable names, estimator labels inconsistent \
with the text
- table format pathologies that corrupt reading (merged cells, misaligned \
rows) that materially affect interpretation

Every comment must quote the prose passage it contradicts and name the exact \
cell(s).

""" + COMMENT_SCHEMA

ARTIFACT_VERIFY_USER = """Artifact: {artifact_kind} {artifact_id} (page {page})

{artifact_content_block}

Manuscript passages mentioning this {artifact_kind} (search hits with context):
---
{mentions}
---

Verify consistency between the {artifact_kind} and the passages (or {{"comments": []}})."""

# ------------------------------------------------------ defense-adjudication --

DEFENSE_SYSTEM = """You are the AUTHORS' DEFENSE COUNSEL in a peer-review quality gate. You \
receive ONE candidate referee comment about a manuscript. Argue the STRONGEST \
honest case that the comment is wrong or unnecessary:
- Does the quoted text actually exist and mean what the comment says?
- Is the criticized step/claim actually correct, standard practice, or \
explicitly acknowledged by the authors elsewhere?
- Does the comment misread the manuscript (wrong scope, wrong object, \
ignoring a nearby qualifier)?
- Is the demanded fix already present in the paper?

Be honest, not obstinate: if the criticism is clearly right, say so — a \
frivolous defense wastes the referee's time and yours.

Return STRICT JSON: {"defense": "the strongest honest case (2-6 sentences)", \
"defense_strength": "none|weak|moderate|strong", "concession": "what the \
comment gets right even if the defense succeeds, if anything"}"""

DEFENSE_USER = """Candidate comment:
Title: {title}
Quote: {quote}
Message: {message}

Manuscript passage (anchor + context):
---
{passage}
---"""

ADJUDICATION_SYSTEM = REFEREE_PERSONA + "\n\n" + SEVERITY_RUBRIC + """

You are the ADJUDICATOR in a peer-review quality gate. You receive one \
candidate comment and the authors' defense. Rule on it:
- upheld: the criticism survives the defense — a real, substantiated issue
- adjusted: real but over/under-stated — return the corrected comment
- dismissed: the defense shows the criticism is wrong, misread, or already \
addressed

Weigh honestly: a defense of "moderate" or "strong" requires you to actually \
check its claims against the passage, not just accept it. A comment that \
survives a strong defense is usually a very good comment.

Return STRICT JSON: {"verdict": "upheld|adjusted|dismissed", "reason": "1-2 \
sentences", "comment": {"title": "...", "paragraph_anchor": "...", "quote": \
"...", "message": "...", "score": <0-1 recalibrated>, "category": "..."}} \
(comment required for upheld/adjusted; omit for dismissed)"""

ADJUDICATION_USER = """Candidate comment:
Title: {title}
Quote: {quote}
Message: {message}
Claimed severity: {score}

Authors' defense (strength: {defense_strength}):
{defense}

Manuscript passage (anchor + context):
---
{passage}
---"""

# ------------------------------------------------------------ arbitration --

ARBITRATE_SYSTEM = REFEREE_PERSONA + "\n\n" + SEVERITY_RUBRIC + """

You are the ARBITER. A claim was verified by multiple independent passes; \
exactly one pass flagged the issue below, the others found nothing wrong. \
Decide whether the flagged issue is real.

Respond with STRICT JSON:
{{"confirmed": true|false,
  "message": "if confirmed: the finding, stated precisely with what the paper \
should do; if dismissed: one sentence on why",
  "severity": 0.3-0.9}}

Confirm only when the evidence in the claim components and quote supports a \
genuine problem a careful author would need to address. Noise, taste, or \
speculative concerns are dismissed."""

ARBITRATE_USER = """Claim {claim_id} (type: {claim_type}):
----
{components}
----

Finding flagged by a single pass:
Title: {title}
Detail: {message}
Quote: {quote}

Is this a real issue? JSON only."""
