"""Find the second-highest salary from an employee table using SQL."""

import sqlite3

SQL_QUERY = """
SELECT MAX(salary) AS second_highest_salary
FROM employees
WHERE salary < (SELECT MAX(salary) FROM employees);
"""


def get_second_highest_salary(conn: sqlite3.Connection) -> float | None:
    """Execute the query and return the second-highest distinct salary."""
    row = conn.execute(SQL_QUERY).fetchone()
    return row[0] if row else None


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, salary REAL)")
        conn.executemany(
            "INSERT INTO employees (name, salary) VALUES (?, ?)",
            [("Alice", 120000), ("Bob", 120000), ("Carol", 95000), ("Dave", 80000)],
        )
        assert get_second_highest_salary(conn) == 95000.0
    print("q121_second_highest_salary.py: all assertions passed.")
