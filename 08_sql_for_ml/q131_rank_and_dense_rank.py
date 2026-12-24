"""Compare RANK() and DENSE_RANK() window functions on tied scores."""

import sqlite3

SQL_QUERY = """
SELECT
    name,
    score,
    RANK() OVER (ORDER BY score DESC) AS rnk,
    DENSE_RANK() OVER (ORDER BY score DESC) AS dense_rnk
FROM scores
ORDER BY score DESC, name ASC;
"""


def compare_ranks(conn: sqlite3.Connection) -> list[tuple[str, int, int, int]]:
    """Return (name, score, rank, dense_rank) rows."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE scores (id INTEGER PRIMARY KEY, name TEXT, score INTEGER)")
        conn.executemany(
            "INSERT INTO scores (name, score) VALUES (?, ?)",
            [("A", 100), ("B", 90), ("C", 90), ("D", 80)],
        )
        assert compare_ranks(conn) == [
            ("A", 100, 1, 1),
            ("B", 90, 2, 2),
            ("C", 90, 2, 2),
            ("D", 80, 4, 3),
        ]
    print("q131_rank_and_dense_rank.py: all assertions passed.")
