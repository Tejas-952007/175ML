"""Perform an INNER JOIN between customers and orders tables."""

import sqlite3

SQL_QUERY = """
SELECT o.id AS order_id, c.name AS customer_name, o.amount
FROM orders o
INNER JOIN customers c ON o.customer_id = c.id
ORDER BY o.id;
"""


def fetch_customer_orders(conn: sqlite3.Connection) -> list[tuple[int, str, float]]:
    """Return matching (order_id, customer_name, amount) rows."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL)")
        conn.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "Alice"), (2, "Bob")])
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(101, 1, 50.0), (102, 2, 75.0), (103, 99, 20.0)])
        assert fetch_customer_orders(conn) == [(101, "Alice", 50.0), (102, "Bob", 75.0)]
    print("q126_inner_join.py: all assertions passed.")
