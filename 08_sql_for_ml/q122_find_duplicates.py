"""Find duplicate records using SQL GROUP BY and HAVING."""

import sqlite3

SQL_QUERY = """
SELECT email, COUNT(*) AS occurrence_count
FROM users
GROUP BY email
HAVING COUNT(*) > 1
ORDER BY email;
"""


def find_duplicate_emails(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    """Return duplicate emails and their counts."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT)")
        conn.executemany(
            "INSERT INTO users (email) VALUES (?)",
            [("a@x.com",), ("b@x.com",), ("a@x.com",), ("c@x.com",), ("b@x.com",), ("b@x.com",)],
        )
        assert find_duplicate_emails(conn) == [("a@x.com", 2), ("b@x.com", 3)]
    print("q122_find_duplicates.py: all assertions passed.")
