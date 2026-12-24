"""Find the top 3 highest-paid employees in each department using DENSE_RANK."""

import sqlite3

SQL_QUERY = """
WITH ranked AS (
    SELECT
        department,
        name,
        salary,
        DENSE_RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS rnk
    FROM employees
)
SELECT department, name, salary
FROM ranked
WHERE rnk <= 3
ORDER BY department, salary DESC, name;
"""


def top3_employees_per_dept(conn: sqlite3.Connection) -> list[tuple[str, str, float]]:
    """Return top 3 employees per department by salary."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute(
            "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, department TEXT, salary REAL)"
        )
        conn.executemany(
            "INSERT INTO employees (name, department, salary) VALUES (?, ?, ?)",
            [
                ("A", "Eng", 150), ("B", "Eng", 140), ("C", "Eng", 130), ("D", "Eng", 110),
                ("E", "HR", 90), ("F", "HR", 80),
            ],
        )
        res = top3_employees_per_dept(conn)
        assert res == [
            ("Eng", "A", 150.0), ("Eng", "B", 140.0), ("Eng", "C", 130.0),
            ("HR", "E", 90.0), ("HR", "F", 80.0),
        ]
    print("q124_top3_employees_per_dept.py: all assertions passed.")
