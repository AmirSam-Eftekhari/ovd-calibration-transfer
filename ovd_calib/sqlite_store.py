"""Disk-backed storage for detection records.

The store preserves insertion order and the legacy JSON detection schema.
It deliberately does not perform semantic validation; io.py remains
responsible for validating detections against ground truth and prompt sets.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class SQLiteDetectionStore:
    """SQLite-backed detection storage with bounded-memory batch insertion."""

    def __init__(self, path: str | Path, *, overwrite: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if self.path.exists() and overwrite:
            self.path.unlink()

        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")

        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS detections (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                image_id INTEGER NOT NULL,
                prompt_id TEXT NOT NULL,
                category_id INTEGER NOT NULL,
                x REAL NOT NULL,
                y REAL NOT NULL,
                w REAL NOT NULL,
                h REAL NOT NULL,
                score REAL NOT NULL,
                query_index INTEGER NOT NULL DEFAULT -1
            );

            CREATE INDEX IF NOT EXISTS idx_detections_group
            ON detections(prompt_id, image_id, category_id);

            CREATE INDEX IF NOT EXISTS idx_detections_image
            ON detections(image_id);
            """
        )
        self.conn.commit()
        self._closed = False

    def set_meta(self, meta: Mapping[str, Any]) -> None:
        """Store the complete inference metadata as JSON."""
        self._ensure_open()
        payload = json.dumps(dict(meta), ensure_ascii=False, allow_nan=False)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO metadata(key, value)
                VALUES ('meta', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (payload,),
            )

    def get_meta(self) -> dict[str, Any]:
        """Return the stored metadata."""
        self._ensure_open()
        row = self.conn.execute(
            "SELECT value FROM metadata WHERE key = 'meta'"
        ).fetchone()

        if row is None:
            raise ValueError("Detection metadata has not been stored")

        return json.loads(row[0])

    def add_batch(self, records: Iterable[Mapping[str, Any]]) -> int:
        """Insert records incrementally with bounded temporary memory."""
        self._ensure_open()

        inserted = 0
        batch_size = 1000
        rows = []

        def insert_rows():
            if not rows:
                return 0
            with self.conn:
                self.conn.executemany(
                    """
                    INSERT INTO detections(
                        image_id, prompt_id, category_id,
                        x, y, w, h, score, query_index
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            count = len(rows)
            rows.clear()
            return count

        for record in records:
            bbox = record["bbox"]
            if len(bbox) != 4:
                raise ValueError("Detection bbox must contain exactly four values")

            rows.append(
                (
                    int(record["image_id"]),
                    str(record["prompt_id"]),
                    int(record["category_id"]),
                    float(bbox[0]),
                    float(bbox[1]),
                    float(bbox[2]),
                    float(bbox[3]),
                    float(record["score"]),
                    int(record.get("query_index", -1)),
                )
            )

            if len(rows) >= batch_size:
                inserted += insert_rows()

        inserted += insert_rows()
        return inserted

    def iter_detections(
        self,
        batch_size: int = 10_000,
        *,
        prompt_ids: Sequence[str] | None = None,
        category_ids: Sequence[int] | None = None,
        image_ids: Sequence[int] | None = None,
    ):
        """Yield detections in insertion order with optional SQL filters."""
        self._ensure_open()

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        filters = (
            ("prompt_id", prompt_ids),
            ("category_id", category_ids),
            ("image_id", image_ids),
        )

        clauses = []
        params = []

        for column, values in filters:
            if values is None:
                continue
            values = list(values)
            if not values:
                return
            clauses.append(
                f"{column} IN ({','.join('?' for _ in values)})"
            )
            params.extend(values)

        where = " WHERE " + " AND ".join(clauses) if clauses else ""

        cursor = self.conn.execute(
            """
            SELECT seq - 1 AS det_id, image_id, prompt_id, category_id,
                   x, y, w, h, score, query_index
            FROM detections
            """
            + where
            + " ORDER BY seq",
            params,
        )

        while True:
            batch = cursor.fetchmany(batch_size)
            if not batch:
                break

            for row in batch:
                (
                    det_id, image_id, prompt_id, category_id,
                    x, y, w, h, score, query_index,
                ) = row

                yield {
                    "det_id": det_id,
                    "image_id": image_id,
                    "prompt_id": prompt_id,
                    "category_id": category_id,
                    "bbox": [x, y, w, h],
                    "score": score,
                    "query_index": query_index,
                }

    def count(self) -> int:
        """Return the number of stored detections."""
        self._ensure_open()
        return int(
            self.conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Detection store is closed")

    def close(self) -> None:
        if not self._closed:
            self.conn.close()
            self._closed = True

    def __enter__(self) -> "SQLiteDetectionStore":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
