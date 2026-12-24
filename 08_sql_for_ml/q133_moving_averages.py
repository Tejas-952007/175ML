"""Calculate a 3-day moving average using SQL window frames."""

import sqlite3

SQL_QUERY = """
SELECT
    day,
    revenue,
    ROUND(
        AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
        2
    ) AS moving_avg_3d
FROM daily_revenue
ORDER BY day;
"""


def calculate_moving_averages(conn: sqlite3.Connection) -> list[tuple[str, float, float]]:
    """Return (day, revenue, 3-day moving average) rows."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE daily_revenue (day TEXT PRIMARY KEY, revenue REAL)")
        conn.executemany(
            "INSERT INTO daily_revenue VALUES (?, ?)",
            [
                ("2026-01-01", 10.0),
                ("2026-01-02", 20.0),
                ("2026-01-03", 30.0),
                ("2026-01-04", 40.0),
            ],
        )
        assert calculate_moving_averages(conn) == [
            ("2026-01-01", 10.0, 10.0),
            ("2026-01-02", 20.0, 15.0),
            ("2026-01-03", 30.0, 20.0),
            ("2026-01-04", 40.0, 30.0),
        ]
    print("q133_moving_averages.py: all assertions passed.")
