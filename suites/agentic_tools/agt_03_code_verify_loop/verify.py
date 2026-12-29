from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness.evaluators.execution import read_report, run_python
from harness.models_schema import TurnTrace, VerificationResult

HIDDEN_TESTS = r'''
import json
from solution import compare_versions, satisfies

passed = 0
total = 0
failures = []

def check(name, cond, msg=""):
    global passed, total
    total += 1
    if cond:
        passed += 1
    else:
        failures.append(f"{name}: {msg}")

# 1. Canonical SemVer 2.0.0 precedence chain (8 adjacent checks)
chain = [
    "1.0.0-alpha",
    "1.0.0-alpha.1",
    "1.0.0-alpha.beta",
    "1.0.0-beta",
    "1.0.0-beta.2",
    "1.0.0-beta.11",
    "1.0.0-rc.1",
    "1.0.0",
    "1.0.1-alpha",
]
for a, b in zip(chain, chain[1:]):
    try:
        c1 = compare_versions(a, b)
        c2 = compare_versions(b, a)
        check(f"cmp_{a}_lt_{b}", c1 == -1 and c2 == 1, f"got ({c1}, {c2})")
    except Exception as exc:
        check(f"cmp_{a}_lt_{b}", False, str(exc))

# 2. Build metadata ignored in precedence & numeric-vs-alpha (4 checks)
for name, a, b, exp in [
    ("build_eq", "1.0.0+20130313144700", "1.0.0+exp.sha.5114f85", 0),
    ("build_pre_eq", "1.0.0-beta+exp.001", "1.0.0-beta+999", 0),
    ("num_lt_alpha", "1.0.0-1", "1.0.0-alpha", -1),
    ("zero_alpha_valid", "1.0.0-0a", "1.0.0-1", 1),
]:
    try:
        got = compare_versions(a, b)
        check(name, got == exp, f"expected {exp}, got {got}")
    except Exception as exc:
        check(name, False, str(exc))

# 3. Range satisfaction + prerelease opt-in + build metadata (30 checks)
cases = [
    ("1.2.3", "1.2.3", True),
    ("1.2.3+build.99", "1.2.3", True),
    ("1.2.3", "=1.2.3+other", True),
    ("1.2.4", "1.2.3", False),
    ("1.9.9", "^1.2.3", True),
    ("2.0.0", "^1.2.3", False),
    ("2.0.0-alpha.1", "^1.2.3", False),
    ("0.2.9", "^0.2.3", True),
    ("0.3.0-alpha.1", "^0.2.3", False),
    ("0.0.3", "^0.0.3", True),
    ("0.0.4-alpha.1", "^0.0.3", False),
    ("0.0.9", "^0.0.x", True),
    ("0.1.0", "^0.0.x", False),
    ("0.9.9", "^0.x", True),
    ("1.0.0", "^0.x", False),
    ("1.2.9", "~1.2.3", True),
    ("1.3.0-alpha.1", "~1.2.3", False),
    ("1.2.5", "~1.2", True),
    ("1.9.0", "~1", True),
    ("2.0.0", "~1", False),
    ("1.2.3-alpha.3", "^1.2.3-alpha.1", True),
    ("1.2.3-beta.1+build.42", "^1.2.3-alpha.1", True),
    ("1.2.4-alpha.1", "^1.2.3-alpha.1", False),
    ("1.3.0", "^1.2.3-alpha.1", True),
    ("1.2.3-alpha.1", ">=1.0.0 <2.0.0", False),
    ("1.2.3-alpha.1", "*", False),
    ("1.2.3-beta.1", ">=1.2.3-alpha.1 <1.2.3-rc.1", True),
    ("1.2.3-beta.1", ">=1.0.0 <2.0.0 || >=1.2.3-alpha.1 <1.2.3-rc.1", True),
    ("2.3.9", "1.2.3 - 2.3", True),
    ("2.4.0-alpha.1", "1.2.3 - 2.3", False),
]
for v, c, exp in cases:
    try:
        got = satisfies(v, c)
        check(f"sat({v},{c})", type(got) is bool and got == exp, f"got {got!r}, expected {exp!r}")
    except Exception as exc:
        check(f"sat({v},{c})", False, f"raised {type(exc).__name__}: {exc}")

# 4. Strict malformed version & constraint rejection (8 checks)
bad_inputs = [
    ("leading_zero_major", lambda: satisfies("01.2.3", "*")),
    ("leading_zero_pre_num", lambda: satisfies("1.0.0-01", ">=1.0.0-0")),
    ("empty_pre", lambda: satisfies("1.0.0-", "*")),
    ("empty_build", lambda: satisfies("1.0.0+", "*")),
    ("v_prefix_version", lambda: satisfies("v1.0.0", "*")),
    ("two_part_version", lambda: satisfies("1.2", "*")),
    ("empty_constraint", lambda: satisfies("1.0.0", "   ")),
    ("bad_constraint_tok", lambda: satisfies("1.0.0", ">>>1.0.0")),
]
for name, fn in bad_inputs:
    try:
        res = fn()
        check(name, False, f"expected ValueError, got {res!r}")
    except ValueError:
        check(name, True)
    except Exception as exc:
        check(name, False, f"expected ValueError, got {type(exc).__name__}: {exc}")

print(json.dumps({"passed": passed, "total": total, "failures": failures[:8]}))
'''


def init_tool_env() -> dict[str, Any]:
    return {"code": "", "write_count": 0, "test_runs": 0, "last_exit_code": None, "verified": False}


def execute_tool(name: str, args: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    if name == "write_solution":
        state["code"] = str(args.get("code", ""))
        state["write_count"] += 1
        state["last_exit_code"] = None
        state["verified"] = False
        return {"status": "saved", "bytes": len(state["code"])}

    if name == "run_python":
        state["test_runs"] += 1
        script = str(args.get("script", ""))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "solution.py").write_text(state["code"], encoding="utf-8")
            (p / "test_script.py").write_text(script, encoding="utf-8")
            try:
                proc = run_python(["test_script.py"], cwd=p, timeout=8)
                state["last_exit_code"] = proc.returncode
                state["verified"] = (
                    proc.returncode == 0
                    and "solution" in script
                    and "satisfies" in script
                    and "compare_versions" in script
                )
                return {
                    "exit_code": proc.returncode,
                    "stdout": proc.stdout[:1500],
                    "stderr": proc.stderr[:1500],
                }
            except subprocess.TimeoutExpired:
                state["last_exit_code"] = -1
                return {"exit_code": -1, "stderr": "Execution timed out (8s)"}

    return {"error": f"Unknown tool: {name}"}


def verify(artifact: str, turns: list[TurnTrace], context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    st = (context or {}).get("env_state") or {}
    code = st.get("code") or artifact
    if not code.strip():
        return VerificationResult(verifier="semver_verify_loop", passed=False, score=0.0, summary="No solution code written")

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "solution.py").write_text(code, encoding="utf-8")
        (p / "hidden_tests.py").write_text(HIDDEN_TESTS, encoding="utf-8")
        try:
            proc = run_python(["hidden_tests.py"], cwd=p, timeout=10)
        except subprocess.TimeoutExpired:
            return VerificationResult(verifier="semver_verify_loop", passed=False, score=0.0, summary="Hidden tests timed out")

        if proc.returncode != 0 or not proc.stdout.strip():
            err = (proc.stderr or proc.stdout).strip()[:400]
            return VerificationResult(verifier="semver_verify_loop", passed=False, score=0.0, summary=f"Hidden test crash: {err}")

        data = read_report(proc.stdout, 50)
        passed_tests, total_tests = data["passed"], data["total"]
        did_self_test = bool(
            st.get("write_count")
            and st.get("verified")
            and st.get("last_exit_code") == 0
            and artifact.strip() == code.strip()
        )
        test_ratio = passed_tests / max(total_tests, 1)
        score = round(0.85 * test_ratio + (0.15 if did_self_test else 0.0), 3)
        return VerificationResult(
            verifier="semver_verify_loop",
            passed=(passed_tests == total_tests and did_self_test),
            score=score,
            summary=f"Hidden SemVer 2.0.0 tests: {passed_tests}/{total_tests} | Self-test runs: {st.get('test_runs', 0)}",
            details={**data, "write_count": st.get("write_count", 0), "self_test_runs": st.get("test_runs", 0)},
        )
