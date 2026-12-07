
import sqlite3
from datetime import date
from pathlib import Path
from langchain_core.tools import tool

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "study.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                course TEXT NOT NULL,
                deadline TEXT NOT NULL
            )
        """)

        count = conn.execute(
            "SELECT COUNT(*) FROM assignments"
        ).fetchone()[0]

        # Add sample assignments only on first setup
        if count == 0:
            conn.executemany("""
                INSERT INTO assignments (name, course, deadline)
                VALUES (?, ?, ?)
            """, [
                ("Machine Learning Assignment",
                 "Machine Learning", "2026-12-15"),
                ("Database Project",
                 "Database Systems", "2026-12-20"),
                ("Python Coursework",
                 "Programming", "2026-12-10")
            ])


@tool
def get_upcoming_deadlines() -> str:
    """Retrieve all assignments that are due today or in the future."""

    today = date.today().isoformat()

    with get_connection() as conn:
        rows = conn.execute("""
            SELECT name, course, deadline
            FROM assignments
            WHERE deadline >= ?
            ORDER BY deadline ASC
        """, (today,)).fetchall()

    if not rows:
        return "There are no upcoming assignments."

    results = []

    for name, course, deadline in rows:
        days_left = (
            date.fromisoformat(deadline) - date.today()
        ).days

        results.append(
            f"{name} | Course: {course} | "
            f"Deadline: {deadline} | Days remaining: {days_left}"
        )

    return "\n".join(results)


if __name__ == "__main__":
    initialize_database()
    print("Database initialized successfully.")
