from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

from utils import timestamp_now


class InspectionDatabase:
    """Простая обертка над SQLite для хранения результатов инспекции."""

    def __init__(self, db_path: str = "inspection_results.db") -> None:
        self.db_path = Path(db_path)
        self._init_database()

    def _connect(self) -> sqlite3.Connection:
        """Создает подключение к SQLite."""
        return sqlite3.connect(self.db_path)

    def _init_database(self) -> None:
        """Создает таблицу, если база запускается впервые."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS inspections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        image_path TEXT,
                        status TEXT NOT NULL,
                        defect_types TEXT,
                        confidence REAL,
                        method TEXT,
                        note TEXT
                    )
                    """
                )
        except sqlite3.Error as exc:
            raise RuntimeError(f"Ошибка инициализации БД: {exc}") from exc

    def save_result(self, image_path: str, result: Dict[str, Any]) -> int:
        """Сохраняет результат анализа и возвращает ID записи."""
        defect_types = ", ".join(result.get("defect_types", []) or [])

        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO inspections (
                        created_at,
                        image_path,
                        status,
                        defect_types,
                        confidence,
                        method,
                        note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp_now(),
                        image_path,
                        result.get("status", "Неизвестно"),
                        defect_types,
                        float(result.get("confidence", 0.0)),
                        result.get("method", "unknown"),
                        result.get("message", ""),
                    ),
                )
                return int(cursor.lastrowid)
        except sqlite3.Error as exc:
            raise RuntimeError(f"Ошибка сохранения в БД: {exc}") from exc

    def get_last_results(self, limit: int = 10) -> List[Tuple[Any, ...]]:
        """Возвращает последние записи для отладки или отчетов."""
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    SELECT id, created_at, image_path, status, defect_types, confidence, method, note
                    FROM inspections
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
                return cursor.fetchall()
        except sqlite3.Error as exc:
            raise RuntimeError(f"Ошибка чтения из БД: {exc}") from exc
