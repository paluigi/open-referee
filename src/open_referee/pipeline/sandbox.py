"""Sandboxed sympy evaluation for formula recomputation.

Runs expressions in an isolated ``python -I`` subprocess: empty environment
(no network credentials, no PATH), private temp cwd, CPU/memory/file-size
rlimits, hard timeout, and a strict input filter before anything is sent.
The runner imports sympy only, parses each expression with a whitelisted
locals table, and prints a JSON array of results.
"""

from __future__ import annotations

import json
import logging
import re
import resource
import subprocess
import sys
import tempfile

logger = logging.getLogger(__name__)

RUNNER = r"""
import json, sys
data = json.load(sys.stdin)
try:
    import sympy
except Exception:
    print(json.dumps([{"ok": False, "error": "sympy unavailable"}] * len(data)))
    sys.exit(0)

SAFE = {
    "sqrt": sympy.sqrt, "log": sympy.log, "ln": sympy.log, "exp": sympy.exp,
    "abs": sympy.Abs, "Min": sympy.Min, "Max": sympy.Max, "sum": sympy.Sum,
    "binomial": sympy.binomial, "factorial": sympy.factorial,
    "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
    "pi": sympy.pi, "E": sympy.E,
}
out = []
for item in data:
    expr = item.get("expression", "")
    subs = item.get("subs") or {}
    try:
        symbols = {k: sympy.Symbol(k) for k in subs}
        e = sympy.sympify(expr, locals={**SAFE, **symbols}, evaluate=True)
        if subs:
            e = e.subs({symbols[k]: sympy.Float(str(v), 15) for k, v in subs.items()})
        v = sympy.N(e, 12)
        out.append({"ok": True, "value": float(v)})
    except Exception as ex:
        out.append({"ok": False, "error": str(ex)[:180]})
sys.stdout.write(json.dumps(out)[:65536])
"""

_BANNED_RE = re.compile(
    r"__|import|lambda|eval|exec|open\s*\(|input\s*\(|getattr|setattr|"
    r"globals|locals\s*\(|compile|os\.|sys\.|subprocess|open\{|\\\n"
)
MAX_EXPR_LEN = 500
MAX_ITEMS = 50
DEFAULT_TIMEOUT_S = 10
MEM_LIMIT_BYTES = 512 * 1024 * 1024


class SandboxDisabled(RuntimeError):
    """Raised when the operator has disabled code execution."""


def _validate(item: dict) -> None:
    expr = item.get("expression", "")
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("empty expression")
    if len(expr) > MAX_EXPR_LEN:
        raise ValueError("expression too long")
    if _BANNED_RE.search(expr):
        raise ValueError("expression contains banned tokens")
    subs = item.get("subs") or {}
    if not isinstance(subs, dict) or len(subs) > 40:
        raise ValueError("bad substitution table")
    for k, v in subs.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", str(k)):
            raise ValueError(f"bad symbol name: {k!r}")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ValueError(f"bad value for {k}: {v!r}")


def _limits() -> None:  # preexec_fn in the child process
    resource.setrlimit(resource.RLIMIT_CPU, (DEFAULT_TIMEOUT_S, DEFAULT_TIMEOUT_S))
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))


def evaluate(items: list[dict], *, timeout_s: int = DEFAULT_TIMEOUT_S) -> list[dict]:
    """Evaluate ``[{"expression": str, "subs": {name: number}}]`` in the sandbox.

    Returns one ``{"ok": bool, "value"?: float, "error"?: str}`` per item;
    validation failures and subprocess crashes degrade to per-item errors,
    never exceptions."""
    if not items:
        return []
    items = items[:MAX_ITEMS]
    results: list[dict] = []
    for item in items:
        try:
            _validate(item)
            results.append(None)  # placeholder
        except ValueError as e:
            results.append({"ok": False, "error": f"rejected: {e}"})
    pending = [it for it, r in zip(items, results, strict=True) if r is None]
    if pending:
        try:
            with tempfile.TemporaryDirectory(prefix="or-sbx-") as tmpdir:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", RUNNER],
                    input=json.dumps(pending).encode(),
                    capture_output=True,
                    timeout=timeout_s + 5,
                    env={},
                    cwd=tmpdir,
                    preexec_fn=_limits,
                )
            batch = json.loads(proc.stdout.decode(errors="replace") or "[]")
        except subprocess.TimeoutExpired:
            batch = [{"ok": False, "error": "sandbox timeout"}] * len(pending)
        except Exception as e:  # noqa: BLE001 - degrade, never crash the run
            logger.warning("sandbox evaluation failed: %s", e)
            batch = [{"ok": False, "error": f"sandbox error: {e}"}] * len(pending)
        it = iter(batch)
        results = [
            r if r is not None else (next(it) or {"ok": False, "error": "no result"})
            for r in results
        ]
    return results


# -------------------------------------------- symbolic & theorem math checks --

MATH_MAX_EXPR_LEN = 600
MATH_MAX_TASKS = 30
MATH_TIMEOUT_S = 12
_VALID_MATH_KINDS = frozenset({"identity", "derivation", "inequality", "matrix"})
_VALID_DERIV_OPS = frozenset({"diff", "integrate", "limit", "series", "solve"})
_VALID_INEQ_RELS = frozenset({"<=", "<", ">=", ">"})
_VALID_MATRIX_OPS = frozenset({"det", "trace", "inv", "matmul", "eigenvals"})

MATH_RUNNER = r"""
import json, math, random, sys

data = json.load(sys.stdin)
try:
    import sympy
except Exception:
    print(json.dumps([{"ok": False, "status": "error", "error": "sympy unavailable"}] * len(data)))
    sys.exit(0)

SAFE = {
    "sqrt": sympy.sqrt, "log": sympy.log, "ln": sympy.log, "exp": sympy.exp,
    "abs": sympy.Abs, "Abs": sympy.Abs, "Min": sympy.Min, "Max": sympy.Max,
    "Sum": sympy.Sum, "Product": sympy.Product,
    "binomial": sympy.binomial, "factorial": sympy.factorial,
    "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan,
    "asin": sympy.asin, "acos": sympy.acos, "atan": sympy.atan,
    "sinh": sympy.sinh, "cosh": sympy.cosh, "tanh": sympy.tanh,
    "erf": sympy.erf, "gamma": sympy.gamma, "beta": sympy.beta,
    "floor": sympy.floor, "ceiling": sympy.ceiling, "Mod": sympy.Mod,
    "Piecewise": sympy.Piecewise, "Rational": sympy.Rational,
    "Matrix": sympy.Matrix, "pi": sympy.pi, "E": sympy.E, "I": sympy.I, "oo": sympy.oo,
}

def _parse_sym_specs(raw_syms):
    specs = {}
    objs = {}
    if not isinstance(raw_syms, dict):
        return specs, objs
    for name, info in raw_syms.items():
        if isinstance(info, str):
            assumptions = [info]
            domain = None
        elif isinstance(info, dict):
            assumptions = list(info.get("assumptions") or [])
            domain = info.get("domain")
        else:
            assumptions = []
            domain = None
        kw = {}
        al = {str(a).lower() for a in assumptions}
        if "integer" in al or "int" in al:
            kw["integer"] = True
        if "positive" in al:
            kw["positive"] = True
        elif "nonnegative" in al:
            kw["nonnegative"] = True
        elif "negative" in al:
            kw["negative"] = True
        elif "real" in al or "unit" in al or "prob" in al or domain is not None:
            kw["real"] = True
        specs[name] = {"assumptions": al, "domain": domain}
        objs[name] = sympy.Symbol(name, **kw)
    return specs, objs

def _sympify(expr_str, objs):
    return sympy.sympify(str(expr_str), locals={**SAFE, **objs}, evaluate=True)

def _ensure_free_symbols(exprs, specs, objs):
    for e in exprs:
        for s in e.free_symbols:
            if s.name not in objs:
                objs[s.name] = sympy.Symbol(s.name, real=True)
                specs[s.name] = {"assumptions": {"real"}, "domain": None}

def _sample_val(spec, rng, idx):
    dom = spec.get("domain")
    al = spec.get("assumptions", set())
    is_int = "integer" in al or "int" in al
    if isinstance(dom, list) and len(dom) == 2:
        lo, hi = float(dom[0]), float(dom[1])
        if is_int:
            ilo, ihi = int(math.ceil(lo)), int(math.floor(hi))
            return ilo if ilo >= ihi else rng.randint(ilo, ihi)
        if idx == 0:
            return lo + 0.01 * (hi - lo)
        if idx == 1:
            return hi - 0.01 * (hi - lo)
        return rng.uniform(lo + 1e-4 * (hi - lo), hi - 1e-4 * (hi - lo))
    if "unit" in al or "prob" in al:
        if idx == 0:
            return 0.01
        if idx == 1:
            return 0.99
        return rng.uniform(0.02, 0.98)
    if "positive" in al:
        return rng.randint(1, 8) if is_int else math.exp(rng.uniform(-2.0, 2.5))
    if "nonnegative" in al:
        if idx == 0:
            return 0
        return rng.randint(0, 8) if is_int else math.exp(rng.uniform(-2.0, 2.5))
    if "negative" in al:
        return -rng.randint(1, 8) if is_int else -math.exp(rng.uniform(-2.0, 2.5))
    if is_int:
        return rng.randint(-5, 5)
    return rng.uniform(-3.0, 3.0)

def _eval_num(expr, subs_map):
    val = sympy.N(expr.subs(subs_map), 15)
    if val.is_real is False:
        c = complex(val)
        if abs(c.imag) > 1e-9:
            return None
        v = c.real
    else:
        v = float(val)
    if math.isnan(v) or math.isinf(v):
        return None
    return v

def _check_equiv(lhs, rhs, specs, objs, rng, n_points=30):
    diff = lhs - rhs
    for fn in (sympy.simplify, sympy.expand, sympy.trigsimp, sympy.powsimp):
        try:
            d = fn(diff)
            if d == 0:
                return {"ok": True, "status": "verified", "method": "symbolic"}
        except Exception:
            pass
    valid = 0
    for i in range(n_points):
        pt = {name: _sample_val(specs[name], rng, i) for name in objs}
        subs_map = {
            objs[k]: sympy.Float(str(v), 15) if isinstance(v, float) else sympy.Integer(v)
            for k, v in pt.items()
        }
        try:
            lv = _eval_num(lhs, subs_map)
            rv = _eval_num(rhs, subs_map)
        except Exception:
            continue
        if lv is None or rv is None:
            continue
        valid += 1
        tol = max(1e-6, 1e-5 * max(abs(lv), abs(rv), 1.0))
        if abs(lv - rv) > tol:
            try:
                sdiff = str(sympy.simplify(diff))[:200]
            except Exception:
                sdiff = str(diff)[:200]
            return {
                "ok": True,
                "status": "falsified",
                "method": "numerical_counterexample",
                "counterexample": {
                    "subs": {k: round(v, 6) if isinstance(v, float) else v for k, v in pt.items()},
                    "lhs_val": round(lv, 8),
                    "rhs_val": round(rv, 8),
                },
                "symbolic_diff": sdiff,
            }
    if valid >= 8:
        return {"ok": True, "status": "verified", "method": "numerical_agreement", "points": valid}
    return {"ok": True, "status": "inconclusive", "points": valid}

def _run_task(task):
    rng = random.Random(42)
    kind = task.get("kind")
    specs, objs = _parse_sym_specs(task.get("symbols") or {})

    if kind == "identity":
        lhs = _sympify(task["lhs"], objs)
        rhs = _sympify(task["rhs"], objs)
        _ensure_free_symbols([lhs, rhs], specs, objs)
        return _check_equiv(lhs, rhs, specs, objs, rng)

    if kind == "derivation":
        op = task.get("operation")
        expr = _sympify(task["expr"], objs)
        expected = _sympify(task["expected"], objs)
        var_name = str(task.get("var", "x"))
        if var_name not in objs:
            objs[var_name] = sympy.Symbol(var_name, real=True)
            specs[var_name] = {"assumptions": {"real"}, "domain": None}
        var = objs[var_name]
        _ensure_free_symbols([expr, expected], specs, objs)

        if op == "diff":
            order = int(task.get("order", 1))
            computed = sympy.diff(expr, var, order)
            res = _check_equiv(computed, expected, specs, objs, rng)
            res["computed"] = str(computed)[:240]
            return res
        if op == "integrate":
            bounds = task.get("bounds")
            if isinstance(bounds, list) and len(bounds) == 2:
                lo = _sympify(bounds[0], objs)
                hi = _sympify(bounds[1], objs)
                computed = sympy.integrate(expr, (var, lo, hi))
                res = _check_equiv(computed, expected, specs, objs, rng)
                res["computed"] = str(computed)[:240]
                return res
            # indefinite integral: verify derivative of expected equals integrand
            d_exp = sympy.diff(expected, var)
            res = _check_equiv(d_exp, expr, specs, objs, rng)
            res["computed"] = str(d_exp)[:240]
            return res
        if op == "limit":
            pt = _sympify(task.get("point", 0), objs)
            computed = sympy.limit(expr, var, pt)
            res = _check_equiv(computed, expected, specs, objs, rng)
            res["computed"] = str(computed)[:240]
            return res
        if op == "series":
            pt = _sympify(task.get("point", 0), objs)
            order = int(task.get("order", 4))
            computed = sympy.series(expr, var, pt, order).removeO()
            res = _check_equiv(computed, expected, specs, objs, rng)
            res["computed"] = str(computed)[:240]
            return res
        if op == "solve":
            # check that var = expected satisfies expr == 0
            substituted = expr.subs(var, expected)
            res = _check_equiv(substituted, sympy.Integer(0), specs, objs, rng)
            res["computed"] = str(substituted)[:240]
            return res
        return {"ok": False, "status": "error", "error": f"unknown derivation op: {op}"}

    if kind == "inequality":
        lhs = _sympify(task["lhs"], objs)
        rhs = _sympify(task["rhs"], objs)
        rel = task.get("relation", "<=")
        _ensure_free_symbols([lhs, rhs], specs, objs)
        gap = rhs - lhs if rel in ("<=", "<") else lhs - rhs
        try:
            sgap = sympy.simplify(gap)
            if rel in ("<=", ">=") and sgap.is_nonnegative is True:
                return {"ok": True, "status": "verified", "method": "symbolic"}
            if rel in ("<", ">") and sgap.is_positive is True:
                return {"ok": True, "status": "verified", "method": "symbolic"}
        except Exception:
            pass
        constraints = [_sympify(c, objs) for c in (task.get("constraints") or [])]
        valid = 0
        for i in range(150):
            pt = {name: _sample_val(specs[name], rng, i) for name in objs}
            subs_map = {
                objs[k]: sympy.Float(str(v), 15) if isinstance(v, float) else sympy.Integer(v)
                for k, v in pt.items()
            }
            ok_c = True
            for c in constraints:
                try:
                    cv = c.subs(subs_map)
                    if isinstance(cv, sympy.Basic) and getattr(cv, "is_Relational", False):
                        if not bool(cv):
                            ok_c = False
                            break
                    else:
                        fcv = _eval_num(c, subs_map)
                        if fcv is None or fcv <= 0:
                            ok_c = False
                            break
                except Exception:
                    ok_c = False
                    break
            if not ok_c:
                continue
            try:
                lv = _eval_num(lhs, subs_map)
                rv = _eval_num(rhs, subs_map)
            except Exception:
                continue
            if lv is None or rv is None:
                continue
            valid += 1
            tol = max(1e-7, 1e-6 * max(abs(lv), abs(rv), 1.0))
            violated = (
                (rel == "<=" and lv > rv + tol)
                or (rel == "<" and lv >= rv + tol)
                or (rel == ">=" and lv < rv - tol)
                or (rel == ">" and lv <= rv - tol)
            )
            if violated:
                return {
                    "ok": True,
                    "status": "falsified",
                    "method": "numerical_counterexample",
                    "counterexample": {
                        "subs": {
                            k: round(v, 6) if isinstance(v, float) else v for k, v in pt.items()
                        },
                        "lhs_val": round(lv, 8),
                        "rhs_val": round(rv, 8),
                    },
                }
        return {"ok": True, "status": "no_counterexample_found", "points": valid}

    if kind == "matrix":
        op = task.get("operation")
        A = sympy.Matrix([[_sympify(cell, objs) for cell in row] for row in task["A"]])
        all_exprs = list(A)
        B = None
        if task.get("B") is not None:
            B = sympy.Matrix([[_sympify(cell, objs) for cell in row] for row in task["B"]])
            all_exprs.extend(list(B))
        if op in ("det", "trace"):
            computed = A.det() if op == "det" else A.trace()
            expected = _sympify(task["expected"], objs)
            _ensure_free_symbols(all_exprs + [expected], specs, objs)
            res = _check_equiv(computed, expected, specs, objs, rng)
            res["computed"] = str(computed)[:240]
            return res
        if op in ("inv", "matmul"):
            computed = A.inv() if op == "inv" else (A * B)
            expected = sympy.Matrix(
                [[_sympify(cell, objs) for cell in row] for row in task["expected"]]
            )
            if computed.shape != expected.shape:
                return {"ok": True, "status": "falsified", "method": "shape_mismatch"}
            _ensure_free_symbols(all_exprs + list(expected), specs, objs)
            for r_i in range(computed.rows):
                for c_i in range(computed.cols):
                    res = _check_equiv(computed[r_i, c_i], expected[r_i, c_i], specs, objs, rng)
                    if res.get("status") == "falsified":
                        res["cell"] = [r_i, c_i]
                        return res
            return {"ok": True, "status": "verified", "method": "elementwise"}
        if op == "eigenvals":
            # check each claimed eigenvalue satisfies det(A - lam*I) == 0
            eigs = [_sympify(e, objs) for e in task["expected"]]
            _ensure_free_symbols(all_exprs + eigs, specs, objs)
            I_n = sympy.eye(A.rows)
            for lam in eigs:
                char_val = (A - lam * I_n).det()
                res = _check_equiv(char_val, sympy.Integer(0), specs, objs, rng)
                if res.get("status") == "falsified":
                    res["eigenvalue"] = str(lam)[:120]
                    return res
            return {"ok": True, "status": "verified", "method": "characteristic_poly"}
        return {"ok": False, "status": "error", "error": f"unknown matrix op: {op}"}

    return {"ok": False, "status": "error", "error": f"unknown kind: {kind}"}

out = []
for task in data:
    try:
        out.append(_run_task(task))
    except Exception as ex:
        out.append({"ok": False, "status": "error", "error": str(ex)[:180]})
sys.stdout.write(json.dumps(out)[:131072])
"""


def _check_expr_str(val: object, field: str) -> None:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"empty {field}")
    if len(val) > MATH_MAX_EXPR_LEN:
        raise ValueError(f"{field} too long")
    if _BANNED_RE.search(val):
        raise ValueError(f"{field} contains banned tokens")


def _validate_math_task(task: dict) -> None:
    if not isinstance(task, dict):
        raise ValueError("task must be a dict")
    kind = task.get("kind")
    if kind not in _VALID_MATH_KINDS:
        raise ValueError(f"unsupported kind: {kind!r}")
    syms = task.get("symbols") or {}
    if not isinstance(syms, dict) or len(syms) > 25:
        raise ValueError("bad symbols table")
    for k in syms:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", str(k)):
            raise ValueError(f"bad symbol name: {k!r}")
    if kind == "identity":
        _check_expr_str(task.get("lhs"), "lhs")
        _check_expr_str(task.get("rhs"), "rhs")
    elif kind == "derivation":
        if task.get("operation") not in _VALID_DERIV_OPS:
            raise ValueError(f"unsupported derivation op: {task.get('operation')!r}")
        _check_expr_str(task.get("expr"), "expr")
        _check_expr_str(task.get("expected"), "expected")
        if "var" in task and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", str(task["var"])):
            raise ValueError(f"bad var name: {task['var']!r}")
        if "point" in task:
            _check_expr_str(str(task["point"]), "point")
        if "bounds" in task and task["bounds"] is not None:
            b = task["bounds"]
            if not isinstance(b, list) or len(b) != 2:
                raise ValueError("bad integration bounds")
            _check_expr_str(str(b[0]), "bounds[0]")
            _check_expr_str(str(b[1]), "bounds[1]")
    elif kind == "inequality":
        _check_expr_str(task.get("lhs"), "lhs")
        _check_expr_str(task.get("rhs"), "rhs")
        if task.get("relation", "<=") not in _VALID_INEQ_RELS:
            raise ValueError(f"unsupported relation: {task.get('relation')!r}")
        for c in task.get("constraints") or []:
            _check_expr_str(c, "constraint")
    elif kind == "matrix":
        op = task.get("operation")
        if op not in _VALID_MATRIX_OPS:
            raise ValueError(f"unsupported matrix op: {op!r}")
        for mkey in ("A", "B"):
            mat = task.get(mkey)
            if mat is None:
                if mkey == "A" or op == "matmul":
                    raise ValueError(f"missing matrix {mkey}")
                continue
            if not isinstance(mat, list) or not (1 <= len(mat) <= 6):
                raise ValueError(f"bad matrix {mkey} size")
            for row in mat:
                if not isinstance(row, list) or not (1 <= len(row) <= 6):
                    raise ValueError(f"bad matrix {mkey} row")
                for cell in row:
                    _check_expr_str(str(cell), f"{mkey} cell")
        exp = task.get("expected")
        if op in ("det", "trace"):
            _check_expr_str(str(exp), "expected")
        elif op == "eigenvals":
            if not isinstance(exp, list) or not (1 <= len(exp) <= 6):
                raise ValueError("bad expected eigenvalues")
            for e in exp:
                _check_expr_str(str(e), "expected eigenvalue")
        else:
            if not isinstance(exp, list) or not (1 <= len(exp) <= 6):
                raise ValueError("bad expected matrix")
            for row in exp:
                if not isinstance(row, list) or not (1 <= len(row) <= 6):
                    raise ValueError("bad expected matrix row")
                for cell in row:
                    _check_expr_str(str(cell), "expected cell")


def check_math(tasks: list[dict], *, timeout_s: int = MATH_TIMEOUT_S) -> list[dict]:
    """Mechanically check symbolic identities, calculus derivations, inequalities,
    and small matrix identities in an isolated sympy subprocess.

    Returns one ``{"ok": bool, "status": "verified"|"falsified"|
    "no_counterexample_found"|"inconclusive"|"error", ...}`` dict per task;
    never raises."""
    if not tasks:
        return []
    tasks = tasks[:MATH_MAX_TASKS]
    results: list[dict | None] = []
    for task in tasks:
        try:
            _validate_math_task(task)
            results.append(None)
        except ValueError as e:
            results.append({"ok": False, "status": "error", "error": f"rejected: {e}"})
    pending = [t for t, r in zip(tasks, results, strict=True) if r is None]
    if pending:
        try:
            with tempfile.TemporaryDirectory(prefix="or-sbx-") as tmpdir:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", MATH_RUNNER],
                    input=json.dumps(pending).encode(),
                    capture_output=True,
                    timeout=timeout_s + 5,
                    env={},
                    cwd=tmpdir,
                    preexec_fn=_limits,
                )
            batch = json.loads(proc.stdout.decode(errors="replace") or "[]")
        except subprocess.TimeoutExpired:
            batch = [{"ok": False, "status": "error", "error": "sandbox timeout"}] * len(pending)
        except Exception as e:  # noqa: BLE001 - degrade, never crash the run
            logger.warning("math sandbox check failed: %s", e)
            batch = [{"ok": False, "status": "error", "error": f"sandbox error: {e}"}] * len(
                pending
            )
        it = iter(batch)
        results = [
            r
            if r is not None
            else (next(it, None) or {"ok": False, "status": "error", "error": "no result"})
            for r in results
        ]
    return [r for r in results if r is not None]
