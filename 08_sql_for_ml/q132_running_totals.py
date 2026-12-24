"""Calculate running totals using SQL window functions."""

import sqlite3

SQL_QUERY = """
SELECT
    tx_date,
    amount,
    SUM(amount) OVER (ORDER BY tx_date ASC, id ASC) AS running_total
FROM ledger
ORDER BY tx_date ASC, id ASC;
"""


def calculate_running_totals(conn: sqlite3.Connection) -> list[tuple[str, float, float]]:
    """Return (tx_date, amount, running_total) rows."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE ledger (id INTEGER PRIMARY KEY, tx_date TEXT, amount REAL)")
        conn.executemany(
            "INSERT INTO ledger (tx_date, amount) VALUES (?, ?)",
            [("2026-01-01", 100.0), ("2026-01-02", 50.0), ("2026-01-03", -20.0)],
        )
        assert calculate_running_totals(conn) == [
            ("2026-01-01", 100.0, 100.0),
            ("2026-01-02", 50.0, 150.0),
            ("2026-01-03", -20.0, 130.0),
        ]
    print("q132_running_totals.py: all assertions passed.")
