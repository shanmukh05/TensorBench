from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness.evaluators.execution import read_report, run_python
from harness.models_schema import VerificationResult

TEST_HARNESS = r'''
import json, random, time
from solution import max_schedule_profit

def check_exact(jobs, cooldown, max_jobs, expected, res):
    assert isinstance(res, tuple) and len(res) == 2, f"Expected (profit, indices), got {type(res)}"
    profit, idxs = res
    assert isinstance(profit, int) and not isinstance(profit, bool), f"profit must be int, got {type(profit)}"
    assert isinstance(idxs, list), f"indices must be list, got {type(idxs)}"
    exp_profit, exp_idxs = expected
    assert profit == exp_profit, f"Expected profit {exp_profit}, got {profit}"
    assert len(idxs) == len(set(idxs)), "Duplicate job indices returned"
    if max_jobs is not None:
        assert len(idxs) <= max_jobs, f"Selected {len(idxs)} > max_jobs={max_jobs}"
    chosen = []
    total = 0
    for i in idxs:
        assert isinstance(i, int) and 0 <= i < len(jobs), f"Index {i} out of bounds"
        s, e, p = jobs[i]
        assert p > 0, "Zero-profit job should not be selected"
        total += p
        chosen.append((s, e, p))
    assert total == profit, f"Sum of selected jobs ({total}) != reported profit ({profit})"
    for a, b in zip(chosen, chosen[1:]):
        assert a[0] < b[0], f"Selected indices not strictly sorted by start time: {chosen}"
        assert a[1] + cooldown <= b[0], f"Overlap/cooldown violated: {a} -> {b} (cd={cooldown})"
    assert idxs == exp_idxs, f"Tie-break mismatch: expected {exp_idxs}, got {idxs}"

def brute_force(jobs, cooldown=0, max_jobs=None):
    n = len(jobs)
    best_p = 0
    best_seq = []
    for mask in range(1 << n):
        picked = [(jobs[i][0], jobs[i][1], jobs[i][2], i) for i in range(n) if (mask >> i) & 1]
        if any(x[2] <= 0 for x in picked):
            continue
        if max_jobs is not None and len(picked) > max_jobs:
            continue
        picked.sort(key=lambda x: (x[0], x[3]))
        ok = True
        for a, b in zip(picked, picked[1:]):
            if a[1] + cooldown > b[0]:
                ok = False
                break
        if not ok:
            continue
        prof = sum(x[2] for x in picked)
        seq = [x[3] for x in picked]
        if prof > best_p or (prof == best_p and seq < best_seq):
            best_p = prof
            best_seq = seq
    return (best_p, best_seq)

tests_run = 0
passed = 0
failures = []

def run_case(name, jobs, cooldown, max_jobs, expected):
    global tests_run, passed
    tests_run += 1
    orig = list(jobs)
    try:
        res = max_schedule_profit(orig, cooldown=cooldown, max_jobs=max_jobs)
        assert orig == jobs, "Input jobs list was mutated"
        check_exact(jobs, cooldown, max_jobs, expected, res)
        passed += 1
    except Exception as exc:
        failures.append(f"{name}: {exc}")

def run_raises(name, jobs, cooldown, max_jobs):
    global tests_run, passed
    tests_run += 1
    try:
        res = max_schedule_profit(list(jobs), cooldown=cooldown, max_jobs=max_jobs)
        failures.append(f"{name}: expected ValueError, got {res}")
    except ValueError:
        passed += 1
    except Exception as exc:
        failures.append(f"{name}: expected ValueError, got {type(exc).__name__}: {exc}")

# 1. Edge cases & validation (12 tests)
run_case("empty", [], 0, None, (0, []))
run_case("zero_profit_only", [(0, 5, 0), (6, 10, 0)], 0, None, (0, []))
run_case("max_jobs_zero", [(0, 5, 100), (6, 10, 200)], 0, 0, (0, []))
run_case("single", [(1, 4, 10)], 5, 1, (10, [0]))
run_case("exact_touch_cd0", [(0, 5, 10), (5, 10, 15)], 0, None, (25, [0, 1]))
run_case("exact_touch_cd1", [(0, 5, 10), (5, 10, 15)], 1, None, (15, [1]))
run_case("exact_touch_cd2_ok", [(0, 5, 10), (7, 10, 15)], 2, None, (25, [0, 1]))
run_raises("neg_cooldown", [(0, 5, 10)], -1, None)
run_raises("neg_max_jobs", [(0, 5, 10)], 0, -2)

# Deliberate lexicographic tie-breaking traps
# Trap A: [0] (start=1, profit=20) vs [1, 2] (start=0, start=3, profit=10+10=20) -> [0] < [1, 2]
run_case("tie_later_start_smaller_idx", [(1, 5, 20), (0, 2, 10), (3, 5, 10)], 0, None, (20, [0]))
# Trap B: same start time, equal profit, earlier index wins over shorter interval
run_case("tie_same_start_diff_len", [(0, 10, 20), (0, 2, 10), (3, 5, 10)], 0, None, (20, [0]))
# Trap C: max_jobs forces different optimal schedule + tie-break
run_case("max_jobs_tiebreak", [(0, 3, 10), (3, 6, 10), (6, 9, 10), (0, 6, 20), (3, 9, 20)], 0, 2, (30, [0, 4]))

# 2. 25 randomized brute-force cross-checks with heavy profit ties & varied cooldown/max_jobs
rng = random.Random(2026)
for k in range(25):
    n = rng.randint(6, 11)
    cd = rng.randint(0, 4)
    mj = rng.choice([None, 1, 2, 3, 4, n])
    jobs = []
    for _ in range(n):
        s = rng.randint(0, 12)
        e = s + rng.randint(1, 6)
        p = rng.choice([0, 5, 5, 10, 10, 15, 20])
        jobs.append((s, e, p))
    exp = brute_force(jobs, cd, mj)
    run_case(f"random_{k}", jobs, cd, mj, exp)

# 3. Performance + tie-break test: N = 25,000, max_jobs = None
# Construct 12,500 independent disjoint pairs of identical intervals with reversed indices:
# pair g: job A at index 2g has (4g, 4g+2, 10), job B at index 2g+1 has (4g, 4g+2, 10).
# Also put higher-index job first in reversed order: index 2g has start 4g+1, index 2g+1 has start 4g,
# both overlap with profit 10 -> index 2g MUST be chosen over 2g+1 even though 2g starts later!
tests_run += 1
try:
    big_jobs = []
    expected_idxs = []
    for g in range(12500):
        base = g * 5
        big_jobs.append((base + 1, base + 3, 10))  # idx 2g (later start, smaller idx -> MUST win!)
        big_jobs.append((base, base + 2, 10))      # idx 2g+1 (earlier start, larger idx)
        expected_idxs.append(2 * g)
    t0 = time.perf_counter()
    res = max_schedule_profit(big_jobs, cooldown=2, max_jobs=None)
    dt = time.perf_counter() - t0
    check_exact(big_jobs, 2, None, (12500 * 10, expected_idxs), res)
    assert dt < 2.5, f"Too slow for N=25k unlimited: {dt:.2f}s"
    passed += 1
except Exception as exc:
    failures.append(f"perf_25k_unlimited: {exc}")

# 4. Performance test: N = 25,000 with max_jobs = 30,000 (>= N must not allocate N*K table!)
tests_run += 1
try:
    big_jobs2 = [(i * 4, i * 4 + 2, (i % 9) + 1) for i in range(25000)]
    t0 = time.perf_counter()
    res = max_schedule_profit(big_jobs2, cooldown=2, max_jobs=30000)
    dt = time.perf_counter() - t0
    exp_p = sum(j[2] for j in big_jobs2)
    check_exact(big_jobs2, 2, 30000, (exp_p, list(range(25000))), res)
    assert dt < 2.5, f"Too slow for N=25k max_jobs=30k: {dt:.2f}s"
    passed += 1
except Exception as exc:
    failures.append(f"perf_25k_large_k: {exc}")

# 5. Performance + correctness test: N = 1,500, max_jobs = 20, cooldown = 2
tests_run += 1
try:
    # 500 blocks of 3 compatible-within-block-incompatible jobs:
    # Block b has profits (10, 10, 10) except 20 chosen blocks have profit 100 at two tied indices.
    k_jobs = []
    top_blocks = set(range(10, 500, 25))  # exactly 20 blocks
    expected_k_idxs = []
    for b in range(500):
        base = b * 6
        p = 100 if b in top_blocks else 10
        # 3 overlapping jobs in block b: idx 3b (later start, smaller idx), 3b+1 (earlier start), 3b+2 (filler)
        k_jobs.append((base + 1, base + 4, p))
        k_jobs.append((base, base + 3, p))
        k_jobs.append((base + 2, base + 4, p - 1))
        if b in top_blocks:
            expected_k_idxs.append(3 * b)
    t0 = time.perf_counter()
    res = max_schedule_profit(k_jobs, cooldown=2, max_jobs=20)
    dt = time.perf_counter() - t0
    check_exact(k_jobs, 2, 20, (20 * 100, expected_k_idxs), res)
    assert dt < 2.5, f"Too slow for N=1500 K=20: {dt:.2f}s"
    passed += 1
except Exception as exc:
    failures.append(f"perf_1500_k20: {exc}")

print(json.dumps({"passed": passed, "total": tests_run, "failures": failures[:8]}))
'''


def verify(artifact: str, **_: Any) -> VerificationResult:
    if not artifact.strip():
        return VerificationResult(verifier="algo_pytest", passed=False, score=0.0, summary="No Python code extracted")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "solution.py").write_text(artifact, encoding="utf-8")
        (tmp_path / "run_tests.py").write_text(TEST_HARNESS, encoding="utf-8")
        try:
            proc = run_python(["run_tests.py"], cwd=tmp_path, timeout=20)
        except subprocess.TimeoutExpired:
            return VerificationResult(verifier="algo_pytest", passed=False, score=0.0, summary="Execution timed out (>20s)")

        if proc.returncode != 0 or not proc.stdout.strip():
            err = (proc.stderr or proc.stdout).strip()[:400]
            return VerificationResult(verifier="algo_pytest", passed=False, score=0.0, summary=f"Runtime/syntax error: {err}")

        data = read_report(proc.stdout, 40)
        p, t = data["passed"], data["total"]
        return VerificationResult(
            verifier="algo_pytest",
            passed=p == t,
            score=round(p / max(t, 1), 3),
            summary=f"Passed {p}/{t} cooldown, max-K, lexicographic tie-break & 25k perf tests",
            details=data,
        )
