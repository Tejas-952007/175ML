"""Find users with at least 3 consecutive activity days using SQL."""

import sqlite3

SQL_QUERY = """
WITH distinct_days AS (
    SELECT DISTINCT user_id, date(activity_date) AS dt
    FROM user_activity
),
grouped AS (
    SELECT
        user_id,
        dt,
        date(dt, '-' || ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY dt) || ' days') AS grp
    FROM distinct_days
)
SELECT DISTINCT user_id
FROM grouped
GROUP BY user_id, grp
HAVING COUNT(*) >= 3
ORDER BY user_id;
"""


def find_consecutive_active_users(conn: sqlite3.Connection) -> list[int]:
    """Return user_ids with >= 3 consecutive days of activity."""
    return [row[0] for row in conn.execute(SQL_QUERY).fetchall()]


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE user_activity (user_id INTEGER, activity_date TEXT)")
        conn.executemany(
            "INSERT INTO user_activity VALUES (?, ?)",
            [
                (1, "2026-01-01"), (1, "2026-01-02"), (1, "2026-01-03"),
                (2, "2026-01-01"), (2, "2026-01-03"), (2, "2026-01-04"),
                (3, "2026-01-05"), (3, "2026-01-06"), (3, "2026-01-07"), (3, "2026-01-08"),
            ],
        )
        assert find_consecutive_active_users(conn) == [1, 3]
    print("q134_consecutive_activity_days.py: all assertions passed.")
