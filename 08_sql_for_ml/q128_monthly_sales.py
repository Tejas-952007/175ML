"""Calculate monthly sales using GROUP BY."""

import sqlite3

SQL_QUERY = """
SELECT strftime('%Y-%m', sale_date) AS month, SUM(amount) AS total_sales
FROM sales
GROUP BY strftime('%Y-%m', sale_date)
ORDER BY month;
"""


def calculate_monthly_sales(conn: sqlite3.Connection) -> list[tuple[str, float]]:
    """Return (YYYY-MM, total_sales) ordered chronologically."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, sale_date TEXT, amount REAL)")
        conn.executemany(
            "INSERT INTO sales (sale_date, amount) VALUES (?, ?)",
            [
                ("2026-01-05", 100.0),
                ("2026-01-20", 150.0),
                ("2026-02-10", 200.0),
                ("2026-03-01", 50.0),
            ],
        )
        assert calculate_monthly_sales(conn) == [
            ("2026-01", 250.0),
            ("2026-02", 200.0),
            ("2026-03", 50.0),
        ]
    print("q128_monthly_sales.py: all assertions passed.")
