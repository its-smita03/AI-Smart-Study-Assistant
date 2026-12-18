"""MySQL database connection utilities."""

from contextlib import contextmanager
import os
import mysql.connector


def get_db_connection():
    """Create and return a MySQL database connection using environment config."""
    db_password = os.getenv("DB_PASSWORD")
    if not db_password:
        raise RuntimeError("DB_PASSWORD is missing. Add it to your .env file.")

    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USER", "studyai_user"),
        password=db_password,
        database=os.getenv("DB_NAME", "smart_study_assistant"),
        connection_timeout=10,
    )


@contextmanager
def db_cursor(dictionary=False, commit=False):
    """Context manager yielding a MySQL cursor with automatic cleanup and rollback."""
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
