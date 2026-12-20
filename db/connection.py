
"""Optimized MySQL database connection utilities with connection pooling."""

from contextlib import contextmanager
import os
import threading

import mysql.connector
from mysql.connector.pooling import MySQLConnectionPool


_pool = None
_pool_lock = threading.Lock()


def get_db_connection():
    """Get a reusable MySQL connection from the connection pool."""
    global _pool

    if _pool is None:
        with _pool_lock:
            if _pool is None:
                db_password = os.getenv("DB_PASSWORD")

                if not db_password:
                    raise RuntimeError("DB_PASSWORD is missing.")

                pool_size = int(os.getenv("DB_POOL_SIZE", "5"))

                _pool = MySQLConnectionPool(
                    pool_name="smart_study_pool",
                    pool_size=pool_size,
                    pool_reset_session=True,
                    host=os.getenv("DB_HOST", "localhost"),
                    port=int(os.getenv("DB_PORT", "3306")),
                    user=os.getenv("DB_USER", "studyai_user"),
                    password=db_password,
                    database=os.getenv(
                        "DB_NAME", "smart_study_assistant"
                    ),
                    connection_timeout=10,
                )

    return _pool.get_connection()


@contextmanager
def db_cursor(dictionary=False, commit=False):
    """Get a pooled connection and automatically clean up."""
    conn = None
    cursor = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=dictionary)

        yield cursor, conn

        if commit:
            conn.commit()

    except Exception:
        if conn and commit:
            conn.rollback()
        raise

    finally:
        if cursor:
            cursor.close()

        if conn:
            conn.close()
            # With MySQLConnectionPool, close() returns
            # the connection to the pool.
