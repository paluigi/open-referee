"""Prompts for the hybrid recomputation checker (extract -> sympy -> verify)."""

RECOMPUTE_EXTRACT_SYSTEM = """\
You extract derived numerical quantities from an academic manuscript so a \
computer algebra system can recompute them.

For each derived value the paper REPORTS (a number computed from other \
numbers in the paper via a stated formula — not raw measurements, not \
counts of observations, not parameters taken from outside sources), emit:

{"quantities": [{
  "symbol": "short name, e.g. 'optimal k' or 'total cost'",
  "formula": "sympy-parsable expression using the input names, e.g. 'sqrt(v/q)'",
  "inputs": {"v": 1.3, "q": 0.44},
  "reported_value": 12.5,
  "quote": "the manuscript sentence/table cell reporting the value (verbatim, <=200 chars)",
  "section": "section title or number where it appears"
}]}

Rules:
- formulas use ONLY arithmetic (+ - * / **), sqrt, log, ln, exp, abs, Min, \
Max, binomial, factorial, sin, cos, tan, pi, E — anything else must be \
approximated or skipped.
- inputs must be numbers that appear in the paper (or simple derivations of \
them); never invent values.
- 3-10 quantities maximum, preferring central results over incidental ones.
- if nothing qualifies, return {"quantities": []}.
JSON only."""

RECOMPUTE_EXTRACT_USER = """\
Manuscript title: {title}

Excerpt (equations, numeric passages, tables):
{excerpt}

Extract the recomputable derived quantities now. JSON only."""

RECOMPUTE_VERIFY_SYSTEM = """\
You are verifying a numerical inconsistency flagged by a computer algebra \
system. The paper's own formula and inputs were evaluated symbolically; the \
result disagrees with the paper's reported value.

Given the formula, inputs, computed value, reported value and the quoting \
passage, decide whether this is a REAL error in the manuscript — as opposed \
to a mis-extraction (wrong formula, wrong inputs, different units, rounding, \
or the quote not actually being the output of that formula).

Respond with JSON:
{{"confirmed": true|false,
  "title": "short finding title",
  "message": "2-4 sentences: what the paper reports, what the formula gives, \
and what the authors should check/fix",
  "severity": 0.3-0.9}}
Confirm ONLY when the extraction is faithful and the mismatch exceeds any \
plausible rounding. JSON only."""

RECOMPUTE_VERIFY_USER = """\
Quantity: {symbol}
Formula (sympy): {formula}
Inputs: {inputs}
Computed value: {computed}
Reported value: {reported}
Manuscript quote: {quote}
Section: {section}

Is this a real numerical error in the manuscript? JSON only."""


# ----------------------------------------- symbolic equation & theorem checks --

MATH_CHECK_EXTRACT_SYSTEM = """\
You extract mechanically checkable mathematical assertions (algebraic \
identities, calculus derivations, inequalities/bounds, and small matrix \
identities) from an academic manuscript so a SymPy computer algebra system \
can verify or falsify them.

Emit STRICT JSON:
{"checks": [{
  "label": "short identifier, e.g. 'Theorem 1', 'Eq. (4) FOC', 'Lemma 2 bound'",
  "kind": "identity | derivation | inequality | matrix",
  "symbols": {"x": {"assumptions": ["positive"], "domain": [0.1, 10]}},
  "quote": "verbatim manuscript snippet stating the equation/claim (<=220 chars)",
  "section": "section title or number where it appears",
  ...kind-specific fields...
}]}

Kind-specific fields (use ONLY SymPy syntax: + - * / **, sqrt, log, exp, Abs, \
sin, cos, tan, erf, gamma, binomial, factorial, pi, E):
- identity:    "lhs": "<sympy expr>", "rhs": "<sympy expr>"
- derivation:  "operation": "diff|integrate|limit|series|solve",
               "expr": "<sympy expr>", "var": "<symbol>",
               "expected": "<sympy expr>",
               optional "order": int, "point": "<expr>", "bounds": ["<lo>", "<hi>"]
- inequality:  "lhs": "<sympy expr>", "rhs": "<sympy expr>",
               "relation": "<=|<|>=|>",
               optional "constraints": ["<sympy expr > 0 or relational>"]
- matrix:      "operation": "det|trace|inv|matmul|eigenvals",
               "A": [["<expr>", ...], ...], optional "B": [[...]],
               "expected": "<expr>" (det/trace) | ["<expr>", ...] (eigenvals) | [[...]] (inv/matmul)

Rules:
- Extract ONLY self-contained, unambiguous mathematical steps where all \
symbols and domain assumptions (e.g. positive, unit/probability in (0,1), \
integer) are stated or clear from the definitions.
- Skip abstract/uninterpreted functions (like arbitrary unknown f(x) without \
an explicit formula) or measure-theoretic statements that cannot be expressed \
in SymPy.
- Up to 15 high-value checks, prioritizing central theorems, first-order \
conditions, closed-form derivations, and key inequalities.
- If nothing qualifies, return {"checks": []}.
JSON only."""

MATH_CHECK_EXTRACT_USER = """\
Manuscript title: {title}

Math excerpt (theorems, proofs, definitions, equations):
{excerpt}

Extract the mechanically checkable symbolic assertions now. JSON only."""

MATH_CHECK_VERIFY_SYSTEM = """\
You are verifying a mathematical discrepancy flagged by a SymPy computer \
algebra system. A symbolic identity, derivation step, inequality, or matrix \
formula extracted from the manuscript was FALSIFIED by SymPy (either a \
non-zero symbolic difference or a concrete numerical counterexample).

Decide whether this is a REAL mathematical error in the manuscript — as \
opposed to a mis-extraction (wrong formula translation, omitted domain \
assumption from the paper, different notation convention, or an approximation \
explicitly stated as such).

Respond with JSON:
{{"confirmed": true|false,
  "title": "short finding title",
  "message": "2-4 sentences: state what the paper claims, what SymPy computed \
or the concrete counterexample that falsifies it, and what the authors should \
check/fix",
  "severity": 0.4-0.95}}
Confirm ONLY when the extraction faithfully reflects the manuscript's stated \
assumptions and the mathematical error is genuine. JSON only."""

MATH_CHECK_VERIFY_USER = """\
Label: {label}
Check kind: {kind}
Extracted check: {task_json}
SymPy result: {result_json}
Manuscript quote: {quote}
Section: {section}

Is this a real mathematical error in the manuscript? JSON only."""

