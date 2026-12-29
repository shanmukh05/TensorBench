from __future__ import annotations

import sqlite3
from contextlib import closing
from random import Random
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult

QUERY = """WITH versions AS (
  SELECT *, ROW_NUMBER() OVER (
    PARTITION BY txn ORDER BY rev DESC, seq DESC
  ) AS rn
  FROM ledger WHERE seq <= {cutoff}{early}
), live AS (
  SELECT * FROM versions WHERE rn=1 AND state='ok'
), totals AS (
  SELECT acct, txn, day, cents,
    SUM(cents) OVER (PARTITION BY acct ORDER BY day
        RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running,
    LAG(cents, 1, 0) OVER (PARTITION BY acct ORDER BY day, txn) AS prior
  FROM live
)
SELECT acct, txn, running, prior,
       DENSE_RANK() OVER (ORDER BY running DESC) AS ranking
FROM totals ORDER BY acct, day, txn"""


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(609 + seed)
    cutoff = 15
    rows = []
    for acct in "ABC":
        a, b, c = rng.sample(range(2, 10), 3)
        rows.extend(
            [
                (acct, acct + "1", 1, 1, 10 * a, "ok"),
                (acct, acct + "2", 1, 2, 10 * b, "ok"),
                (acct, acct + "3", 1, 2, 10 * c, "ok"),
                (acct, acct + "4", 1, 3, -10 * a, "ok"),
            ]
        )
    rows += [("A", "A2", 2, 2, 0, "void"), ("C", "C1", 2, 1, 0, "void"), ("B", "B2", 2, 3, None, "ok")]
    rng.shuffle(rows)
    rows += [("C", "C3", 2, 1, 40, "ok"), ("B", "B1", 2, 1, 0, "void")]
    values = [(i, *row) for i, row in enumerate(rows, 1)]
    sql = QUERY.format(cutoff=cutoff, early="")
    early = QUERY.format(cutoff=cutoff, early=" AND state='ok'")
    # Only the benchmark's fixed SQL runs. Candidate output is always data.
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE ledger(seq INT, acct TEXT, txn TEXT, rev INT, day INT, cents INT, state TEXT)"
        )
        db.executemany("INSERT INTO ledger VALUES(?,?,?,?,?,?,?)", values)
        expected = {}
        for prefix, query in [("original", sql), ("early", early)]:
            records = db.execute(query).fetchall()
            for acct in "ABC":
                expected[f"{prefix}_{acct}"] = [list(r[1:]) for r in records if r[0] == acct]
    table = "\n".join(" ".join("NULL" if x is None else str(x) for x in row) for row in values)
    prompt = f"""Evaluate the SQLite query exactly. Only acct, txn and state are text.
ledger:
seq acct txn rev day cents state
{table}

{sql}

Now evaluate a second version with AND state='ok' added to the WHERE
inside versions. Keep the filter in live as well. Change nothing else.
Return six arrays named original_A, original_B, original_C, early_A, early_B,
early_C. Each contains that account's rows in query order, dropping only
the acct column. Each row is [txn, running, prior, ranking]. Use JSON null
for SQL NULL. Compute ranks before splitting rows by account."""
    return prompt, {"expected": expected}


def verify(artifact: str, context: dict[str, Any] | None = None, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="code_06_temporal_sql", passed=False, score=0.0, summary=f"Invalid JSON: {exc}")
    expected = (context or {}).get("expected")
    if not expected:
        _, default_ctx = build_prompt(0)
        expected = default_ctx["expected"]
    return grade_fields("code_06_temporal_sql", data, expected)
