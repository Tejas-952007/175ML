"""Calculate average salary department-wise using SQL."""

import sqlite3

SQL_QUERY = """
SELECT department, ROUND(AVG(salary), 2) AS avg_salary
FROM employees
GROUP BY department
ORDER BY department;
"""


def avg_salary_by_department(conn: sqlite3.Connection) -> list[tuple[str, float]]:
    """Return (department, avg_salary) rows sorted by department."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, department TEXT, salary REAL)")
        conn.executemany(
            "INSERT INTO employees (department, salary) VALUES (?, ?)",
            [("Eng", 100000), ("Eng", 120000), ("Sales", 70000), ("Sales", 90000)],
        )
        assert avg_salary_by_department(conn) == [("Eng", 110000.0), ("Sales", 80000.0)]
    print("q123_avg_salary_by_dept.py: all assertions passed.")
