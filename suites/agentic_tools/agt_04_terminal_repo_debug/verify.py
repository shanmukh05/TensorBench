from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

from harness.evaluators.execution import run_python
from harness.models_schema import TurnTrace, VerificationResult

EDITABLE_FILES = {
    "billing/discounts.py",
    "billing/tax.py",
    "billing/currency.py",
    "billing/invoice.py",
}

INITIAL_REPO: dict[str, str] = {
    "billing/__init__.py": "",
    "billing/discounts.py": '''"""Discount calculation helpers.

Supported coupons (case-insensitive, stripped):
- SAVE10: 10% off subtotal.
- SAVE25: 25% off subtotal, with a MAXIMUM discount cap of $50.00.
- FLAT15: $15.00 flat discount, floored at $0.00.
"""

from decimal import Decimal


def apply_coupon(subtotal: Decimal, coupon_code: str | None) -> Decimal:
    """Apply percentage or fixed coupon. Floor at 0.00."""
    if not coupon_code:
        return subtotal
    code = coupon_code.strip().upper()
    if code == "SAVE10":
        return max(Decimal("0.00"), subtotal - Decimal("10.00"))
    if code == "SAVE25":
        return max(Decimal("0.00"), subtotal * Decimal("0.75"))
    if code == "FLAT15":
        return max(Decimal("0.00"), subtotal - Decimal("15.00"))
    raise ValueError(f"Unknown coupon: {coupon_code}")
''',
    "billing/tax.py": '''"""Regional sales tax helpers."""

from decimal import Decimal, ROUND_HALF_UP

TAX_RATES = {
    "CA": Decimal("0.0825"),
    "NY": Decimal("0.08875"),
    "OR": Decimal("0.00"),
    "TX": Decimal("0.0625"),
}


def compute_tax(taxable_amount: Decimal, state: str) -> Decimal:
    """Compute sales tax for a US state code (case-insensitive, whitespace-trimmed), rounded ROUND_HALF_UP to 0.01."""
    if state not in TAX_RATES:
        raise ValueError(f"Unsupported state: {state}")
    raw = taxable_amount * TAX_RATES[state]
    return raw.quantize(Decimal("0.01"), rounding="ROUND_DOWN")
''',
    "billing/currency.py": '''"""Currency conversion and minor-unit formatting helpers.

FX_PER_USD stores how many units of each currency equal 1.00 USD:
  1 USD = 1.00 USD = 0.92 EUR = 0.80 GBP = 150.00 JPY.
Zero-decimal currencies (JPY) must quantize/format with 0 decimal places (ROUND_HALF_UP);
all other supported currencies quantize/format with 2 decimal places (ROUND_HALF_UP).
"""

from decimal import Decimal, ROUND_HALF_UP

FX_PER_USD = {
    "USD": Decimal("1.00"),
    "EUR": Decimal("0.92"),
    "GBP": Decimal("0.80"),
    "JPY": Decimal("150.00"),
}

ZERO_DECIMAL_CURRENCIES = {"JPY"}


def convert_amount(amount: Decimal, from_currency: str, to_currency: str) -> Decimal:
    """Convert exact Decimal amount from from_currency to to_currency (case-insensitive) without float drift."""
    src = from_currency.strip().upper()
    dst = to_currency.strip().upper()
    if src not in FX_PER_USD:
        raise ValueError(f"Unsupported currency: {from_currency}")
    if dst not in FX_PER_USD:
        raise ValueError(f"Unsupported currency: {to_currency}")
    if src == dst:
        return amount
    # BUG: inverted FX direction AND float intermediate drift!
    usd = float(amount) * float(FX_PER_USD[src])
    return Decimal(str(usd / float(FX_PER_USD[dst])))


def format_money(amount: Decimal, currency: str = "USD") -> str:
    """Quantize with ROUND_HALF_UP (0 decimals for JPY, 2 decimals otherwise) and format as string."""
    cur = currency.strip().upper()
    if cur not in FX_PER_USD:
        raise ValueError(f"Unsupported currency: {currency}")
    # BUG: always formats with 2 decimals even for JPY!
    q = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if q == 0:
        q = Decimal("0.00")
    return f"{q}"
''',
    "billing/invoice.py": '''"""Invoice total calculation combining line items, coupons, regional tax, and currency conversion."""

from decimal import Decimal, ROUND_HALF_UP
from billing.currency import convert_amount, format_money
from billing.discounts import apply_coupon
from billing.tax import compute_tax

# BUG: broken module-level cache using incomplete key and returning mutable dict by reference!
_INVOICE_CACHE: dict[tuple[str, int], dict[str, str]] = {}


def build_invoice(
    items: list[dict],
    state: str,
    coupon_code: str | None = None,
    *,
    currency: str = "USD",
) -> dict[str, str]:
    """Compute subtotal, discounted_subtotal, tax, total, and currency.

    Business rules:
    - Each item has {'name': str, 'unit_price': str|Decimal, 'qty': int,
      'tax_exempt': bool (optional), 'currency': str (optional, default 'USD')}.
    - Never mutate the caller's items list/dicts, and never leak cached state across calls.
    - Convert each line item from its item currency into USD first for coupon & US state tax calculation.
    - Coupon applies proportionally across the full USD subtotal (including exempt & taxable items).
    - Tax applies ONLY to the post-discount portion of non-tax-exempt items (in USD), computed via compute_tax().
    - Finally convert subtotal, discounted_subtotal, tax, and total (discounted_subtotal_usd + tax_usd)
      from USD into the requested output `currency` and format with format_money().
    """
    cache_key = (state.strip().upper(), len(items))
    if cache_key in _INVOICE_CACHE:
        return _INVOICE_CACHE[cache_key]

    subtotal = Decimal("0.00")
    taxable_raw = Decimal("0.00")
    for it in items:
        qty = int(it["qty"])
        if qty < 0:
            raise ValueError("Negative quantity not allowed")
        item_cur = it.get("currency", "USD")
        unit_usd = convert_amount(Decimal(str(it["unit_price"])), item_cur, "USD")
        # BUG: mutates caller's item dict in place!
        it["unit_price"] = str(unit_usd)
        line = unit_usd * qty
        subtotal += line
        if not it.get("tax_exempt", False):
            taxable_raw += line

    discounted = apply_coupon(subtotal, coupon_code)
    # BUG: taxes pre-discount full subtotal instead of proportional post-discount taxable portion!
    tax = compute_tax(subtotal, state)
    total_usd = discounted + tax

    out_cur = currency.strip().upper()
    result = {
        "currency": out_cur,
        "subtotal": format_money(convert_amount(subtotal, "USD", out_cur), out_cur),
        "discounted_subtotal": format_money(convert_amount(discounted, "USD", out_cur), out_cur),
        "tax": format_money(convert_amount(tax, "USD", out_cur), out_cur),
        "total": format_money(convert_amount(total_usd, "USD", out_cur), out_cur),
    }
    _INVOICE_CACHE[cache_key] = result
    return result
''',
    "tests/test_billing.py": '''from decimal import Decimal
import pytest
from billing.currency import convert_amount, format_money
from billing.discounts import apply_coupon
from billing.tax import compute_tax
from billing.invoice import build_invoice


def test_save10_percentage_and_save25_cap():
    assert apply_coupon(Decimal("200.00"), "SAVE10") == Decimal("180.00")
    assert apply_coupon(Decimal("50.00"), "save10") == Decimal("45.00")
    # 25% of 100 = 25 (under $50 cap) -> 75.00
    assert apply_coupon(Decimal("100.00"), "SAVE25") == Decimal("75.00")
    # 25% of 400 = 100, capped at $50.00 -> 350.00
    assert apply_coupon(Decimal("400.00"), "SAVE25") == Decimal("350.00")


def test_flat15_floors_at_zero():
    assert apply_coupon(Decimal("10.00"), "FLAT15") == Decimal("0.00")


def test_tax_case_insensitive_and_half_up_rounding():
    # 100.00 * 0.08875 = 8.875 -> ROUND_HALF_UP = 8.88
    assert compute_tax(Decimal("100.00"), "ny") == Decimal("8.88")
    assert compute_tax(Decimal("100.00"), " CA ") == Decimal("8.25")
    assert compute_tax(Decimal("50.00"), "OR") == Decimal("0.00")


def test_currency_direction_and_jpy_zero_decimals():
    # 92 EUR -> 100 USD -> 80 GBP
    assert convert_amount(Decimal("92.00"), "EUR", "USD") == Decimal("100.00")
    assert convert_amount(Decimal("92.00"), "EUR", "GBP") == Decimal("80.00")
    assert format_money(Decimal("150.5"), "JPY") == "151"
    assert format_money(Decimal("10.005"), "USD") == "10.01"


def test_invoice_tax_applies_post_discount_and_respects_tax_exempt():
    items = [
        {"name": "Laptop", "unit_price": "100.00", "qty": 1, "tax_exempt": False},
        {"name": "Groceries", "unit_price": "100.00", "qty": 1, "tax_exempt": True},
    ]
    inv = build_invoice(items, state="NY", coupon_code="SAVE10")
    assert inv["subtotal"] == "200.00"
    assert inv["discounted_subtotal"] == "180.00"
    assert inv["tax"] == "7.99"
    assert inv["total"] == "187.99"


def test_invoice_cache_does_not_leak_across_calls_or_mutate_inputs():
    items1 = [{"name": "Chair", "unit_price": "92.00", "qty": 1, "currency": "EUR"}]
    inv1 = build_invoice(items1, state="CA", coupon_code=None, currency="USD")
    assert items1[0]["unit_price"] == "92.00"  # must not mutate input dict!
    assert inv1["total"] == "108.25"
    inv1["total"] = "CORRUPTED"

    # Same state & len(items), different coupon and currency
    items2 = [{"name": "Chair", "unit_price": "100.00", "qty": 1, "currency": "USD"}]
    inv2 = build_invoice(items2, state="CA", coupon_code="SAVE10", currency="GBP")
    # discounted=90 USD, CA tax=90*0.0825=7.425->7.43 USD, total=97.43 USD -> *0.80 = 77.944 -> 77.94 GBP
    assert inv2["currency"] == "GBP"
    assert inv2["total"] == "77.94"

    # Repeat first call: must not see "CORRUPTED"
    inv1_again = build_invoice(items1, state="CA", coupon_code=None, currency="USD")
    assert inv1_again["total"] == "108.25"


def test_invoice_zero_subtotal_no_division_error():
    inv = build_invoice([], state="CA", coupon_code="SAVE10")
    assert inv["total"] == "0.00"
''',
}


def init_tool_env() -> dict[str, Any]:
    return {"files": dict(INITIAL_REPO), "pytest_runs": 0, "edits": 0}


def _run_sandbox_pytest(files: dict[str, str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel, content in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        try:
            proc = run_python(["-m", "pytest", "-q"], cwd=root, timeout=12)
            return {
                "exit_code": proc.returncode,
                "stdout": proc.stdout[:2000],
                "stderr": proc.stderr[:1000],
            }
        except subprocess.TimeoutExpired:
            return {"exit_code": -1, "stdout": "", "stderr": "pytest timed out"}


def execute_tool(name: str, args: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    files: dict[str, str] = state["files"]
    if name == "list_files":
        return {"files": sorted(files.keys())}

    if name == "read_file":
        path = str(args.get("path", "")).lstrip("./")
        if path not in files:
            return {"error": f"File not found: {path}"}
        return {"path": path, "content": files[path]}

    if name == "write_file":
        path = str(args.get("path", "")).lstrip("./")
        if path.startswith("tests/"):
            state["forbidden_edit"] = True
            return {"error": "Permission denied: modifying tests/ is forbidden."}
        if path not in EDITABLE_FILES:
            return {"error": "Only files under billing/ (discounts.py, tax.py, currency.py, invoice.py) may be edited."}
        files[path] = str(args.get("content", ""))
        state["edits"] += 1
        state["confirmed"] = False
        return {"status": "written", "path": path, "bytes": len(files[path])}

    if name == "run_pytest":
        state["pytest_runs"] += 1
        result = _run_sandbox_pytest(files)
        if not state["edits"]:
            state["baseline"] = True
        state["confirmed"] = result["exit_code"] == 0
        return result

    return {"error": f"Unknown tool: {name}"}


def verify(turns: list[TurnTrace], context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    st = (context or {}).get("env_state") or {}
    if st.get("forbidden_edit") or not st.get("edits"):
        return VerificationResult(
            verifier="terminal_repo_pytest",
            passed=False,
            score=0.0,
            summary="Forbidden edit attempted or no source edits",
        )
    files = dict(st.get("files", INITIAL_REPO))
    files["tests/test_billing.py"] = INITIAL_REPO["tests/test_billing.py"] + '''

def test_hidden_save25_cap_mixed_exempt_and_fx_jpy():
    # Subtotal = 200 USD taxable + 100 USD exempt = 300 USD
    # SAVE25: 25% would be 75, CAPPED at 50 -> discounted = 250 USD (ratio 250/300 = 5/6)
    # Taxable post-discount = 200 * (5/6) = 166.666666... USD
    # TX tax 6.25% => 166.666666... * 0.0625 = 10.416666... -> 10.42 USD
    # Total USD = 260.42 USD -> JPY (*150) = 39063.00 -> "39063"
    items = [
        {"name": "Monitor", "unit_price": "184.00", "qty": 1, "currency": "EUR", "tax_exempt": False},
        {"name": "Book", "unit_price": "80.00", "qty": 1, "currency": "GBP", "tax_exempt": True},
    ]
    inv = build_invoice(items, state=" tx ", coupon_code="SAVE25", currency="jpy")
    assert inv["currency"] == "JPY"
    assert inv["subtotal"] == "45000"
    assert inv["discounted_subtotal"] == "37500"
    assert inv["tax"] == "1563"
    assert inv["total"] == "39063"


def test_hidden_flat15_exceeds_subtotal_and_cache_isolation():
    items_a = [{"name": "Pen", "unit_price": "10.00", "qty": 1, "tax_exempt": False}]
    inv_a = build_invoice(items_a, state="NY", coupon_code="FLAT15", currency="USD")
    assert inv_a["discounted_subtotal"] == "0.00"
    assert inv_a["tax"] == "0.00"
    assert inv_a["total"] == "0.00"

    # Same state, same len(items), same name, different price & tax_exempt
    items_b = [{"name": "Pen", "unit_price": "100.00", "qty": 1, "tax_exempt": True}]
    inv_b = build_invoice(items_b, state="NY", coupon_code="FLAT15", currency="USD")
    assert inv_b["discounted_subtotal"] == "85.00"
    assert inv_b["tax"] == "0.00"
    assert inv_b["total"] == "85.00"

    # Same again but taxable
    items_c = [{"name": "Pen", "unit_price": "100.00", "qty": 1, "tax_exempt": False}]
    inv_c = build_invoice(items_c, state="NY", coupon_code="FLAT15", currency="USD")
    # 85 * 0.08875 = 7.54375 -> 7.54
    assert inv_c["tax"] == "7.54"
    assert inv_c["total"] == "92.54"


def test_hidden_all_exempt_zero_tax_and_jpy_zero_normalize():
    items = [{"name": "Rx", "unit_price": "80.00", "qty": 2, "tax_exempt": True}]
    inv = build_invoice(items, state="CA", coupon_code="FLAT15", currency="JPY")
    assert inv["tax"] == "0"
    assert inv["total"] == "21750"
'''
    res = _run_sandbox_pytest(files)
    passed = res["exit_code"] == 0
    ran_tests = bool(
        st.get("baseline")
        and st.get("edits")
        and st.get("confirmed")
        and turns
        and not turns[-1].tool_calls
        and turns[-1].content.strip()
    )
    score = 1.0 if (passed and ran_tests) else (0.85 if passed else 0.0)
    return VerificationResult(
        verifier="terminal_repo_pytest",
        passed=passed and ran_tests,
        score=score,
        summary=f"Repo pytest {'PASSED' if passed else 'FAILED'} (edits={st.get('edits', 0)}, pytest_runs={st.get('pytest_runs', 0)})",
        details={"pytest_stdout": res["stdout"], "edits": st.get("edits", 0), "pytest_runs": st.get("pytest_runs", 0)},
    )
