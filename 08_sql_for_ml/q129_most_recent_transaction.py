"""Find the most recent transaction for each customer using ROW_NUMBER."""

import sqlite3

SQL_QUERY = """
WITH ranked AS (
    SELECT
        customer_id,
        tx_date,
        amount,
        ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY tx_date DESC, id DESC) AS rn
    FROM transactions
)
SELECT customer_id, tx_date, amount
FROM ranked
WHERE rn = 1
ORDER BY customer_id;
"""


def most_recent_transactions(conn: sqlite3.Connection) -> list[tuple[int, str, float]]:
    """Return the latest (customer_id, tx_date, amount) per customer."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute(
            "CREATE TABLE transactions (id INTEGER PRIMARY KEY, customer_id INTEGER, tx_date TEXT, amount REAL)"
        )
        conn.executemany(
            "INSERT INTO transactions (customer_id, tx_date, amount) VALUES (?, ?, ?)",
            [
                (1, "2026-01-01", 25.0),
                (1, "2026-02-15", 60.0),
                (2, "2026-01-10", 40.0),
                (2, "2026-01-10", 55.0),
            ],
        )
        assert most_recent_transactions(conn) == [
            (1, "2026-02-15", 60.0),
            (2, "2026-01-10", 55.0),
        ]
    print("q129_most_recent_transaction.py: all assertions passed.")
