"""Database package for AI Smart Study Assistant."""

from db.connection import get_db_connection, db_cursor
from db.migrations import run_safe_migrations

__all__ = ["get_db_connection", "db_cursor", "run_safe_migrations"]
