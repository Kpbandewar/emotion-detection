from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from typing import List, Tuple

DB_NAME = "emotion_app.db"


def init_db() -> None:
    with closing(sqlite3.connect(DB_NAME)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS employee_emotions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )


def insert_emotion(employee_id: str, emotion: str, confidence: float) -> None:
    ts = datetime.utcnow().isoformat(timespec="seconds")
    with closing(sqlite3.connect(DB_NAME)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO employee_emotions (employee_id, emotion, confidence, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (employee_id, emotion, float(confidence), ts),
            )


def get_recent_emotions(employee_id: str) -> List[Tuple]:
    with closing(sqlite3.connect(DB_NAME)) as conn:
        cursor = conn.execute(
            """
            SELECT id, employee_id, emotion, confidence, timestamp
            FROM employee_emotions
            WHERE employee_id = ?
            ORDER BY id DESC
            LIMIT 5
            """,
            (employee_id,),
        )
        return cursor.fetchall()


def get_all_data() -> List[Tuple]:
    with closing(sqlite3.connect(DB_NAME)) as conn:
        cursor = conn.execute(
            """
            SELECT id, employee_id, emotion, confidence, timestamp
            FROM employee_emotions
            ORDER BY id DESC
            """
        )
        return cursor.fetchall()
