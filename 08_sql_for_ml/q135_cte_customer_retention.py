"""Write a CTE to calculate month-over-month customer retention rate."""

import sqlite3

SQL_QUERY = """
WITH monthly_customers AS (
    SELECT DISTINCT
        customer_id,
        strftime('%Y-%m', order_date) AS ym
    FROM orders
),
retention_pairs AS (
    SELECT
        curr.ym AS month,
        COUNT(DISTINCT curr.customer_id) AS active_customers,
        COUNT(DISTINCT nxt.customer_id) AS retained_next_month
    FROM monthly_customers curr
    LEFT JOIN monthly_customers nxt
        ON curr.customer_id = nxt.customer_id
        AND strftime('%Y-%m', date(curr.ym || '-01', '+1 month')) = nxt.ym
    GROUP BY curr.ym
)
SELECT
    month,
    active_customers,
    retained_next_month,
    ROUND(100.0 * retained_next_month / active_customers, 2) AS retention_pct
FROM retention_pairs
ORDER BY month;
"""


def calculate_customer_retention(conn: sqlite3.Connection) -> list[tuple[str, int, int, float]]:
    """Return (month, active_customers, retained_next_month, retention_pct)."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT)")
        conn.executemany(
            "INSERT INTO orders (customer_id, order_date) VALUES (?, ?)",
            [
                (1, "2026-01-05"), (2, "2026-01-12"), (3, "2026-01-20"),
                (1, "2026-02-02"), (2, "2026-02-18"),
                (1, "2026-03-10"),
            ],
        )
        res = calculate_customer_retention(conn)
        assert res == [
            ("2026-01", 3, 2, 66.67),
            ("2026-02", 2, 1, 50.0),
            ("2026-03", 1, 0, 0.0),
        ]
    print("q135_cte_customer_retention.py: all assertions passed.")
