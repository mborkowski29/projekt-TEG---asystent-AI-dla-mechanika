import sqlite3
from pathlib import Path
from contextlib import closing


STORAGE_PATH = Path(__file__).resolve().parent / "storage"
STORAGE_PATH.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = STORAGE_PATH / "rozmowy.db"


def initialize_database():
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL
            )
        """)

        connection.commit()


def load_conversations():
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        rows = connection.execute("""
            SELECT thread_id, title
            FROM conversations
            ORDER BY rowid
        """).fetchall()

    return {
        thread_id: {"title": title}
        for thread_id, title in rows
    }


def save_conversation(thread_id, title):
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        connection.execute("""
            INSERT INTO conversations (thread_id, title)
            VALUES (?, ?)
        """, (thread_id, title))

        connection.commit()


def rename_conversation(thread_id, title):
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        connection.execute("""
            UPDATE conversations
            SET title = ?
            WHERE thread_id = ?
        """, (title, thread_id))

        connection.commit()


def delete_conversation(thread_id):
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        connection.execute("""
            DELETE FROM conversations
            WHERE thread_id = ?
        """, (thread_id,))

        connection.commit()