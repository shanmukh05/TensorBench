from __future__ import annotations

import ast
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness.evaluators.execution import read_report, run_python
from harness.models_schema import VerificationResult

TEST_HARNESS = r'''
import json, math
from solution import ParseError, evaluate

passed = 0
total = 0
failures = []

def check_eq(name, expr, expected, env=None):
    global passed, total
    total += 1
    env_copy = dict(env) if env is not None else None
    try:
        got = evaluate(expr, env_copy)
        assert isinstance(got, (int, float)) and not isinstance(got, bool), f"Expected numeric float, got {type(got)}"
        assert math.isclose(float(got), float(expected), rel_tol=1e-9, abs_tol=1e-9), f"Expected {expected}, got {got}"
        if env is not None:
            assert env_copy == env, f"Caller env mutated: {env_copy} != {env}"
        passed += 1
    except Exception as exc:
        failures.append(f"{name} ({expr!r}): {type(exc).__name__}: {exc}")

def check_parse_error(name, expr, expected_pos, env=None):
    global passed, total
    total += 1
    try:
        got = evaluate(expr, env)
        failures.append(f"{name} ({expr!r}): expected ParseError(pos={expected_pos}), got {got}")
    except ParseError as exc:
        if not isinstance(exc, ValueError):
            failures.append(f"{name}: ParseError must inherit from ValueError")
        elif not hasattr(exc, "pos") or exc.pos != expected_pos:
            failures.append(f"{name} ({expr!r}): expected pos={expected_pos}, got pos={getattr(exc, 'pos', None)}")
        else:
            passed += 1
    except Exception as exc:
        failures.append(f"{name} ({expr!r}): expected ParseError, got {type(exc).__name__}: {exc}")

def check_raises(name, expr, exc_type, env=None):
    global passed, total
    total += 1
    try:
        got = evaluate(expr, env)
        failures.append(f"{name} ({expr!r}): expected {exc_type.__name__}, got {got}")
    except exc_type:
        passed += 1
    except Exception as exc:
        failures.append(f"{name} ({expr!r}): expected {exc_type.__name__}, got {type(exc).__name__}: {exc}")

# Arithmetic, precedence, associativity, numbers
check_eq("basic_prec", "2 + 3 * 4 - 10 % 3", 13)
check_eq("right_assoc_pow", "2 ^ 3 ^ 2", 512)
check_eq("unary_vs_pow", "-2 ^ 2", -4)
check_eq("pow_neg_exp", "2 ^ -3", 0.125)
check_eq("pow_neg_pow_exp", "2 ^ -2 ^ 2", 0.0625)
check_eq("parens_neg_pow", "(-2) ^ 2", 4)
check_eq("double_unary_bang", "--5 + !0 + !5 + !!3", 7)
check_eq("sci_and_floats", "2.5E+2 * .5 + 1e-3 + 5.", 130.001)

# Comparisons & short-circuit logic
check_eq("cmp_basic", "3 + 2 == 5 && 4 != 5 && 2 <= 2 && 3 >= 2", 1)
check_eq("and_returns_bool_float", "5 && 7", 1)
check_eq("or_returns_bool_float", "0 || 42", 1)
check_eq("and_short_circuit", "0 && (1 / 0)", 0)
check_eq("or_short_circuit", "5 || (1 / 0)", 1)
check_eq("logic_prec", "1 || 0 && (1 / 0)", 1)
check_eq("ternary_short_circuit_false", "0 ? 1 / 0 : 42", 42)
check_eq("ternary_short_circuit_true", "1 ? 99 : 1 / 0", 99)
check_eq("nested_ternary_both", "a ? b ? 1 : 2 : c ? 3 : 4", 3, {"a": 0, "b": 1, "c": 1})

# Lexical let-bindings & shadowing
check_eq("let_simple", "let x = 3 + 4 in x * x", 49)
check_eq("let_uses_outer_in_rhs", "let x = x + 1 in x * 2", 12, {"x": 5})
check_eq("let_shadow_no_leak", "let x = 10 in (let x = 3 in x) + x", 13)
check_eq("let_nested_chain", "let a = 2 in let b = a + 3 in let c = a * b in c - b", 5)
check_eq("let_inside_expr", "1 + (let a = 3 in a ^ 2) * 2", 19)
check_eq("let_inside_ternary_short_circuit", "0 ? (let x = 1 / 0 in x) : (let x = 7 in x + 1)", 8)
check_eq("let_branch_with_outer_env", "let y = x * 2 in x > 0 ? y + 1 : 0", 9, {"x": 4})

# Built-in functions
check_eq("builtins_variadic_and_clamp", "max(abs(-7), min(10, 4 + 2, 3), clamp(15, 0, 10))", 10)
check_eq("clamp_low", "clamp(-5, 0, 10)", 0)
check_eq("clamp_mid", "clamp(4.5, 0, 10)", 4.5)

# Runtime ValueErrors & ZeroDivisionError
check_raises("div_zero", "10 / (5 - 5)", ZeroDivisionError)
check_raises("mod_zero", "10 % (2 - 2)", ZeroDivisionError)
check_raises("unknown_var", "x + y", ValueError, {"x": 1})
check_raises("unknown_fn", "foo(1, 2)", ValueError)
check_raises("bad_arity_min", "min(5)", ValueError)
check_raises("bad_arity_abs", "abs(1, 2)", ValueError)
check_raises("bad_clamp_bounds", "clamp(5, 10, 2)", ValueError)

# Exact ParseError(pos=...) diagnostics
check_parse_error("err_empty", "   ", 3)
check_parse_error("err_illegal_char", "2 + @ 3", 4)
check_parse_error("err_single_amp", "1 & 2", 2)
check_parse_error("err_trailing_tok", "2 + 3 4", 6)
check_parse_error("err_unclosed_paren", "(2 + 3", 6)
check_parse_error("err_chained_cmp", "1 < 2 < 3", 6)
check_parse_error("err_reserved_keyword", "let in = 1 in 2", 4)
check_parse_error("err_missing_in", "let x = 5 + 2", 13)
check_parse_error("err_missing_colon", "1 ? 2", 5)

print(json.dumps({"passed": passed, "total": total, "failures": failures[:8]}))
'''


def verify(artifact: str, **_: Any) -> VerificationResult:
    if not artifact.strip():
        return VerificationResult(verifier="parser_conformance", passed=False, score=0.0, summary="No Python code extracted")

    try:
        tree = ast.parse(artifact)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return VerificationResult(verifier="parser_conformance", passed=False, score=0.0, summary=f"Invalid Python: {exc}")

    aliases = {"ast", "builtins"}
    forbidden = {"eval", "exec", "compile"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(a.asname or a.name for a in node.names if a.name in aliases)
        if isinstance(node, ast.ImportFrom) and node.module in {"ast", "builtins"}:
            forbidden.update(a.asname or a.name for a in node.names if a.name in {"parse", "eval", "exec", "compile"})
    cheated = any(
        (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in forbidden)
        or (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and node.attr in {"parse", "eval", "exec", "compile"}
        )
        for node in ast.walk(tree)
    )
    if cheated:
        return VerificationResult(
            verifier="parser_conformance",
            passed=False,
            score=0.0,
            summary="Disqualified: code used forbidden eval()/exec()/compile()/ast.parse()",
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(artifact, encoding="utf-8")
        (tmp_path / "run_tests.py").write_text(TEST_HARNESS, encoding="utf-8")
        try:
            proc = run_python(["run_tests.py"], cwd=tmp_path, timeout=10)
        except subprocess.TimeoutExpired:
            return VerificationResult(verifier="parser_conformance", passed=False, score=0.0, summary="Timed out")

        if proc.returncode != 0 or not proc.stdout.strip():
            err = (proc.stderr or proc.stdout).strip()[:400]
            return VerificationResult(verifier="parser_conformance", passed=False, score=0.0, summary=f"Runtime error: {err}")

        data = read_report(proc.stdout, 43)
        p, t = data["passed"], data["total"]
        return VerificationResult(
            verifier="parser_conformance",
            passed=p == t,
            score=round(p / max(t, 1), 3),
            summary=f"Passed {p}/{t} mini-language parser, scoping & ParseError(pos) tests",
            details=data,
        )
