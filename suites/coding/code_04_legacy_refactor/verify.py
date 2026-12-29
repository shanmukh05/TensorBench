from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness.evaluators.execution import read_report, run_python
from harness.models_schema import VerificationResult

TEST_HARNESS = r'''
import json
from decimal import Decimal
from solution import prorate_plan_change, calculate_cycle_invoice

passed = 0
total = 0
failures = []

def assert_eq(a, b):
    assert a == b, f"Expected {b!r}, got {a!r}"
    return True

def run(name, fn):
    global passed, total
    total += 1
    try:
        fn()
        passed += 1
    except Exception as exc:
        failures.append(f"{name}: {type(exc).__name__}: {exc}")

PLANS = {
    "starter": [(5, "20.00"), (15, "15.00"), (None, "10.00")],
    "pro": [(5, "40.00"), (15, "30.00"), (None, "20.00")],
    "enterprise": [(None, "50.00")],
}

# --- Part 1: Legacy prorate_plan_change tests (10 tests) ---
run("upgrade_mid_april_30d", lambda: assert_eq(
    prorate_plan_change("20.00", "50.00", 15, year=2026, month=4),
    {"unused_credit": "10.00", "new_charge": "25.00", "amount_due": "15.00", "carryover_credit": "0.00"},
))
run("downgrade_negative_allowed", lambda: assert_eq(
    prorate_plan_change("60.00", "30.00", 10, year=2026, month=4, allow_negative_credit=True),
    {"unused_credit": "40.00", "new_charge": "20.00", "amount_due": "-20.00", "carryover_credit": "0.00"},
))
run("leap_feb_2024_29d", lambda: assert_eq(
    prorate_plan_change("29.00", "58.00", 10, year=2024, month=2),
    {"unused_credit": "19.00", "new_charge": "38.00", "amount_due": "19.00", "carryover_credit": "0.00"},
))
run("century_nonleap_feb_2100_28d", lambda: assert_eq(
    prorate_plan_change("28.00", "56.00", 7, year=2100, month=2),
    {"unused_credit": "21.00", "new_charge": "42.00", "amount_due": "21.00", "carryover_credit": "0.00"},
))
run("century_leap_feb_2000_29d", lambda: assert_eq(
    prorate_plan_change("29.00", "58.00", 0, year=2000, month=2),
    {"unused_credit": "29.00", "new_charge": "58.00", "amount_due": "29.00", "carryover_credit": "0.00"},
))
run("day_end_zero_due_no_neg_zero", lambda: assert_eq(
    prorate_plan_change("10.00", "40.00", 30, billing_period_days=30),
    {"unused_credit": "0.00", "new_charge": "0.00", "amount_due": "0.00", "carryover_credit": "0.00"},
))
run("decimal_half_up_exact", lambda: assert_eq(
    prorate_plan_change("0.00", "10.01", 1, billing_period_days=2),
    {"unused_credit": "0.00", "new_charge": "5.01", "amount_due": "5.01", "carryover_credit": "0.00"},
))
run("downgrade_carryover_and_prior_credit", lambda: assert_eq(
    prorate_plan_change("60.00", "30.00", 10, year=2026, month=4, allow_negative_credit=False, prior_credit="5.50"),
    {"unused_credit": "40.00", "new_charge": "20.00", "amount_due": "0.00", "carryover_credit": "25.50"},
))
run("prior_credit_reduces_upgrade", lambda: assert_eq(
    prorate_plan_change("20.00", "50.00", 15, year=2026, month=4, allow_negative_credit=False, prior_credit="20.00"),
    {"unused_credit": "10.00", "new_charge": "25.00", "amount_due": "0.00", "carryover_credit": "5.00"},
))
def test_prorate_validation():
    for kwargs in [
        dict(old_monthly_price="10", new_monthly_price="20", days_used=-1, billing_period_days=30),
        dict(old_monthly_price="10", new_monthly_price="20", days_used=31, billing_period_days=30),
        dict(old_monthly_price="-1", new_monthly_price="20", days_used=5, billing_period_days=30),
        dict(old_monthly_price="10", new_monthly_price="20", days_used=5, billing_period_days=0),
        dict(old_monthly_price="10", new_monthly_price="20", days_used=5, prior_credit="-1.00"),
    ]:
        try:
            prorate_plan_change(**kwargs)
            raise AssertionError(f"Expected ValueError for {kwargs}")
        except ValueError:
            pass
run("prorate_validation", test_prorate_validation)

# --- Part 2: calculate_cycle_invoice tests (10 tests) ---

# 11. Graduated multi-tier seat pricing (no events): starter 18 seats = 5*20 + 10*15 + 3*10 = 280.00
run("cycle_graduated_tiers_no_events", lambda: assert_eq(
    calculate_cycle_invoice(2026, 4, "starter", 18, [], plans=PLANS),
    {
        "total_days": 30, "initial_prepaid": "280.00", "effective_cycle_charge": "280.00",
        "net_proration": "0.00", "amount_due": "0.00", "carryover_credit": "0.00",
        "final_plan": "starter", "final_seats": 18,
    },
))

# 12. Mid-cycle upgrade then downgrade in leap-year Feb 2024 (29 days):
# Initial: starter 5 seats = 100.00
# Day 10: upgrade to pro 8 seats = 5*40 + 3*30 = 290.00 (days 10..20 => 10 days)
# Day 20: downgrade to starter 3 seats = 3*20 = 60.00 (days 20..29 => 9 days)
# Effective = (100*10 + 290*10 + 60*9) / 29 = (1000 + 2900 + 540) / 29 = 4440 / 29 = 153.103448... -> 153.10
# Net = 4440/29 - 100 = 1540/29 = 53.103448... -> 53.10
run("cycle_upgrade_then_downgrade_leap_feb", lambda: assert_eq(
    calculate_cycle_invoice(
        2024, 2, "starter", 5,
        [
            {"day": 20, "plan": "starter", "seats": 3, "event_id": "e2"},
            {"day": 10, "plan": "pro", "seats": 8, "event_id": "e1"},
        ],
        plans=PLANS,
    ),
    {
        "total_days": 29, "initial_prepaid": "100.00", "effective_cycle_charge": "153.10",
        "net_proration": "53.10", "amount_due": "53.10", "carryover_credit": "0.00",
        "final_plan": "starter", "final_seats": 3,
    },
))

# 13. Idempotency: duplicate event_ids ignored (even if later duplicate has different payload!)
run("cycle_idempotent_event_dedup", lambda: assert_eq(
    calculate_cycle_invoice(
        2026, 4, "starter", 5,  # 100.00
        [
            {"day": 15, "seats": 10, "event_id": "evt-1"},      # 5*20 + 5*15 = 175.00
            {"day": 15, "seats": 20, "event_id": "evt-1"},      # DUPLICATE id -> MUST ignore!
            {"day": 20, "plan": "pro", "event_id": "evt-1"},    # DUPLICATE id -> MUST ignore!
        ],
        plans=PLANS,
    ),
    # 15 days @ 100 + 15 days @ 175 = 137.50; net = 37.50
    {
        "total_days": 30, "initial_prepaid": "100.00", "effective_cycle_charge": "137.50",
        "net_proration": "37.50", "amount_due": "37.50", "carryover_credit": "0.00",
        "final_plan": "starter", "final_seats": 10,
    },
))

# 14. Same-day distinct events collapse stably & inherit unchanged fields
run("cycle_same_day_collapse_and_inherit", lambda: assert_eq(
    calculate_cycle_invoice(
        2026, 4, "starter", 5,  # 100.00
        [
            {"day": 15, "plan": "pro"},       # pro, 5 seats
            {"day": 15, "seats": 10},         # pro, 10 seats = 5*40 + 5*30 = 350.00
        ],
        plans=PLANS,
    ),
    # 15 days @ 100 + 15 days @ 350 = 225.00; net = 125.00
    {
        "total_days": 30, "initial_prepaid": "100.00", "effective_cycle_charge": "225.00",
        "net_proration": "125.00", "amount_due": "125.00", "carryover_credit": "0.00",
        "final_plan": "pro", "final_seats": 10,
    },
))

# 15. Unrounded segment accumulation prevents rounding drift!
# 3 segments of 1 day each in 3-day period: rates 1.00, 1.00, 1.00 -> exact 1.00 (not 0.33*3 = 0.99!)
# Even better: rates 10.00 (1d), 10.00 (1d), 10.00 (1d) vs rates 20.00 (1d), 20.00 (1d), 50.00 (1d):
# starter 1 seat = 20, pro 1 seat = 40, enterprise 1 seat = 50 -> (20 + 40 + 50)/3 = 110/3 = 36.6666... -> 36.67
# If rounded per segment: 6.67 + 13.33 + 16.67 = 36.67, wait try: 1 seat starter(20) day 0, 1 seat starter(20) day 1, 1 seat enterprise(50) day 2?
# Better: custom plan with $1.00, $1.00, $1.00 over 3 days: if rounded per segment 0.33+0.33+0.33 = 0.99 != 1.00!
def test_unrounded_segment_sum():
    tiny_plans = {"a": [(None, "1.00")], "b": [(None, "1.00")], "c": [(None, "1.00")]}
    r = calculate_cycle_invoice(
        2026, 4, "a", 1,
        [{"day": 1, "plan": "b"}, {"day": 2, "plan": "c"}],
        plans=tiny_plans, billing_period_days=3,
    )
    assert_eq(r["effective_cycle_charge"], "1.00")
    assert_eq(r["net_proration"], "0.00")
    # Also test 3 segments of 10.01/6 + 10.01/6 + ... -> 1.01 over 3 days: 3 segments of (1/3)*1.00 + (1/3)*1.00 + (1/3)*4.00 = 2.00
    # Rounded per segment would be 0.33 + 0.33 + 1.33 = 1.99!
    tiny2 = {"p1": [(None, "1.00")], "p4": [(None, "4.00")]}
    r2 = calculate_cycle_invoice(
        2026, 4, "p1", 1,
        [{"day": 1, "plan": "p1"}, {"day": 2, "plan": "p4"}],
        plans=tiny2, billing_period_days=3,
    )
    assert_eq(r2["effective_cycle_charge"], "2.00")
    assert_eq(r2["net_proration"], "1.00")
run("cycle_unrounded_segment_sum", test_unrounded_segment_sum)

# 16. Day-0 event replaces full cycle while initial_prepaid stays original; Day-end event contributes 0
run("cycle_day0_and_day_end_boundaries", lambda: assert_eq(
    calculate_cycle_invoice(
        2026, 4, "starter", 5,  # initial_prepaid = 100.00
        [
            {"day": 0, "plan": "pro", "seats": 5},       # 200.00 for all 30 days
            {"day": 30, "plan": "enterprise", "seats": 2},  # 0 days remaining, updates final_*
        ],
        plans=PLANS,
    ),
    {
        "total_days": 30, "initial_prepaid": "100.00", "effective_cycle_charge": "200.00",
        "net_proration": "100.00", "amount_due": "100.00", "carryover_credit": "0.00",
        "final_plan": "enterprise", "final_seats": 2,
    },
))

# 17. Downgrade to 0 seats + prior_credit carryover (allow_negative_credit=False)
run("cycle_downgrade_to_zero_seats_carryover", lambda: assert_eq(
    calculate_cycle_invoice(
        2026, 4, "pro", 5,  # 200.00
        [{"day": 15, "seats": 0}],  # 15d @ 200 + 15d @ 0 = 100.00; net = -100.00
        plans=PLANS, prior_credit="12.34", allow_negative_credit=False,
    ),
    {
        "total_days": 30, "initial_prepaid": "200.00", "effective_cycle_charge": "100.00",
        "net_proration": "-100.00", "amount_due": "0.00", "carryover_credit": "112.34",
        "final_plan": "pro", "final_seats": 0,
    },
))

# 18. Downgrade with allow_negative_credit=True & prior_credit
run("cycle_allow_negative_credit_true", lambda: assert_eq(
    calculate_cycle_invoice(
        2026, 4, "pro", 5,
        [{"day": 15, "seats": 0}],
        plans=PLANS, prior_credit="10.00", allow_negative_credit=True,
    ),
    {
        "total_days": 30, "initial_prepaid": "200.00", "effective_cycle_charge": "100.00",
        "net_proration": "-100.00", "amount_due": "-110.00", "carryover_credit": "0.00",
        "final_plan": "pro", "final_seats": 0,
    },
))

# 19. Non-mutation of caller's events list
def test_no_mutation():
    evts = [{"day": 20, "seats": 2, "event_id": "a"}, {"day": 10, "seats": 4, "event_id": "b"}]
    snap = [dict(e) for e in evts]
    r = calculate_cycle_invoice(2026, 4, "starter", 5, evts, plans=PLANS)
    assert_eq(evts, snap)
    # 10d@100 + 10d@80 + 10d@40 = 2200/30 = 73.33; net = -26.67; carryover = 26.67
    assert_eq(r["effective_cycle_charge"], "73.33")
    assert_eq(r["carryover_credit"], "26.67")
run("cycle_no_mutation", test_no_mutation)

# 20. Validation errors in calculate_cycle_invoice
def test_cycle_validation():
    bad_calls = [
        lambda: calculate_cycle_invoice(2026, 4, "unknown", 5, [], plans=PLANS),
        lambda: calculate_cycle_invoice(2026, 4, "starter", -1, [], plans=PLANS),
        lambda: calculate_cycle_invoice(2026, 4, "starter", 5, [{"day": 31, "seats": 6}], plans=PLANS),
        lambda: calculate_cycle_invoice(2026, 4, "starter", 5, [{"day": -1, "seats": 6}], plans=PLANS),
        lambda: calculate_cycle_invoice(2026, 4, "starter", 5, [{"day": 5, "seats": -2}], plans=PLANS),
        lambda: calculate_cycle_invoice(2026, 4, "starter", 5, [{"day": 5, "plan": "nope"}], plans=PLANS),
        lambda: calculate_cycle_invoice(2026, 4, "starter", 5, [], plans=PLANS, prior_credit="-0.01"),
        lambda: calculate_cycle_invoice(2026, 4, "starter", 5, [], plans=PLANS, billing_period_days=0),
    ]
    for fn in bad_calls:
        try:
            fn()
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass
run("cycle_validation", test_cycle_validation)

print(json.dumps({"passed": passed, "total": total, "failures": failures[:8]}))
'''


def verify(artifact: str, **_: Any) -> VerificationResult:
    if not artifact.strip():
        return VerificationResult(verifier="legacy_refactor_tests", passed=False, score=0.0, summary="No Python code extracted")

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "solution.py").write_text(artifact, encoding="utf-8")
        (p / "run_tests.py").write_text(TEST_HARNESS, encoding="utf-8")
        try:
            proc = run_python(["run_tests.py"], cwd=p, timeout=10)
        except subprocess.TimeoutExpired:
            return VerificationResult(verifier="legacy_refactor_tests", passed=False, score=0.0, summary="Timed out")

        if proc.returncode != 0 or not proc.stdout.strip():
            return VerificationResult(
                verifier="legacy_refactor_tests",
                passed=False,
                score=0.0,
                summary=f"Runtime error: {(proc.stderr or proc.stdout).strip()[:400]}",
            )
        data = read_report(proc.stdout, 20)
        ok, tot = data["passed"], data["total"]
        return VerificationResult(
            verifier="legacy_refactor_tests",
            passed=ok == tot,
            score=round(ok / max(tot, 1), 3),
            summary=f"Passed {ok}/{tot} legacy + multi-tier cycle proration tests",
            details=data,
        )
