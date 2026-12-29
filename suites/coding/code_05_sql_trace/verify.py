from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import Any

from harness.evaluators.structured import grade_fields, parse_object
from harness.models_schema import VerificationResult

ACCOUNTS = [(1,), (2,), (3,), (4,), (5,), (6,)]
PAYMENTS = [
    (1, 100, "ok"),
    (1, 100, "ok"),
    (1, 40, "void"),
    (2, None, "ok"),
    (3, 70, "void"),
    (5, 120, "ok"),
    (5, 120, "ok"),
    (5, -30, "ok"),
    (5, None, "ok"),
    (6, 50, "ok"),
    (6, -50, "ok"),
]
LABELS = [
    (1, "red"),
    (1, "gold"),
    (2, "red"),
    (4, "new"),
    (4, "red"),
    (5, "vip"),
    (5, "vip"),
    (5, None),
    (6, None),
]

JOIN_QUERY = """
SELECT a.id, COUNT(*), COUNT(p.cents), COALESCE(SUM(p.cents), 0), COUNT(l.tag), COUNT(DISTINCT l.tag)
FROM accounts a
LEFT JOIN payments p ON p.account_id=a.id AND p.state='ok'
LEFT JOIN labels l ON l.account_id=a.id
GROUP BY a.id ORDER BY a.id;
"""

INTENDED_QUERY = """
SELECT a.id, COALESCE(SUM(p.cents), 0)
FROM accounts a
LEFT JOIN payments p ON p.account_id=a.id AND p.state='ok'
GROUP BY a.id ORDER BY a.id;
"""


def compute_expected() -> dict[str, list[int]]:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE accounts(id INT)")
        db.execute("CREATE TABLE payments(account_id INT, cents INT, state TEXT)")
        db.execute("CREATE TABLE labels(account_id INT, tag TEXT)")
        db.executemany("INSERT INTO accounts VALUES(?)", ACCOUNTS)
        db.executemany("INSERT INTO payments VALUES(?,?,?)", PAYMENTS)
        db.executemany("INSERT INTO labels VALUES(?,?)", LABELS)
        join_rows = db.execute(JOIN_QUERY).fetchall()
        intended_map = dict(db.execute(INTENDED_QUERY).fetchall())
    return {f"a{row[0]}": [*row[1:], intended_map[row[0]]] for row in join_rows}


def verify(artifact: str, **_: Any) -> VerificationResult:
    try:
        data = parse_object(artifact)
    except (ValueError, RecursionError) as exc:
        return VerificationResult(verifier="code_05_sql_trace", passed=False, score=0.0, summary=f"Invalid JSON: {exc}")
    return grade_fields("code_05_sql_trace", data, compute_expected())
