"""Perform a LEFT JOIN and identify unmatched records."""

import sqlite3

SQL_QUERY = """
SELECT u.id, u.username
FROM users u
LEFT JOIN profiles p ON u.id = p.user_id
WHERE p.user_id IS NULL
ORDER BY u.id;
"""


def find_unmatched_users(conn: sqlite3.Connection) -> list[tuple[int, str]]:
    """Return users who have no corresponding row in profiles."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT)")
        conn.execute("CREATE TABLE profiles (user_id INTEGER PRIMARY KEY, bio TEXT)")
        conn.executemany("INSERT INTO users VALUES (?, ?)", [(1, "u1"), (2, "u2"), (3, "u3")])
        conn.executemany("INSERT INTO profiles VALUES (?, ?)", [(1, "bio1"), (3, "bio3")])
        assert find_unmatched_users(conn) == [(2, "u2")]
    print("q127_left_join_unmatched.py: all assertions passed.")
