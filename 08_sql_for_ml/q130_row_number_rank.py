"""Use ROW_NUMBER() to assign unique sequential ranks to records."""

import sqlite3

SQL_QUERY = """
SELECT
    name,
    score,
    ROW_NUMBER() OVER (ORDER BY score DESC, name ASC) AS row_num
FROM players
ORDER BY row_num;
"""


def rank_with_row_number(conn: sqlite3.Connection) -> list[tuple[str, int, int]]:
    """Return (name, score, row_num) ordered by score descending."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE players (id INTEGER PRIMARY KEY, name TEXT, score INTEGER)")
        conn.executemany(
            "INSERT INTO players (name, score) VALUES (?, ?)",
            [("Alice", 95), ("Bob", 95), ("Carol", 80)],
        )
        assert rank_with_row_number(conn) == [
            ("Alice", 95, 1),
            ("Bob", 95, 2),
            ("Carol", 80, 3),
        ]
    print("q130_row_number_rank.py: all assertions passed.")
