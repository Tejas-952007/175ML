"""Find customers who have never placed an order using LEFT JOIN."""

import sqlite3

SQL_QUERY = """
SELECT c.id, c.name
FROM customers c
LEFT JOIN orders o ON c.id = o.customer_id
WHERE o.id IS NULL
ORDER BY c.id;
"""


def customers_without_orders(conn: sqlite3.Connection) -> list[tuple[int, str]]:
    """Return (id, name) for customers with zero orders."""
    return conn.execute(SQL_QUERY).fetchall()


if __name__ == "__main__":
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER)")
        conn.executemany("INSERT INTO customers VALUES (?, ?)", [(1, "Alice"), (2, "Bob"), (3, "Carol")])
        conn.executemany("INSERT INTO orders VALUES (?, ?)", [(10, 1), (11, 1)])
        assert customers_without_orders(conn) == [(2, "Bob"), (3, "Carol")]
    print("q125_customers_without_orders.py: all assertions passed.")
