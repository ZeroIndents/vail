"""SQLite-backed training data store for the adaptive staircase darkness model.

Holds three things:
- ``samples``: one row per camera per poll cycle (feature vector + assigned label)
- ``corrections``: audit trail of every manual correction via the HTTP API
- ``model_meta``: per-camera training results (accuracy, estimator, importances)

The store opens a short-lived connection per call (WAL mode) so the daemon thread and
the correction-server thread can write concurrently without sharing a connection.
"""

import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

# Feature vector order shared by the store, the classifier and the model bundle.
FEATURE_COLUMNS = (
    "stair_luma",
    "window_luma",
    "outdoor_sky_luma",
    "outdoor_ground_luma",
    "pv_watts",
    "sun_elevation",
    "sun_azimuth",
    "hour_sin",
    "hour_cos",
    "switch_state",
    "ambient_luma",
)

LABELS = ("BRIGHT", "DIM", "DARK")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    camera_id TEXT NOT NULL,
    stair_luma REAL,
    window_luma REAL,
    outdoor_sky_luma REAL,
    outdoor_ground_luma REAL,
    pv_watts REAL,
    sun_elevation REAL,
    sun_azimuth REAL,
    hour_sin REAL,
    hour_cos REAL,
    switch_state TEXT,
    ambient_luma REAL,
    auto_label TEXT NOT NULL,
    manual_label TEXT,
    effective_label TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_samples_camera_ts ON samples (camera_id, timestamp);

CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    camera_id TEXT NOT NULL,
    old_label TEXT,
    new_label TEXT NOT NULL,
    reason TEXT
);

CREATE TABLE IF NOT EXISTS model_meta (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    trained_at REAL NOT NULL,
    sample_count INTEGER NOT NULL,
    accuracy REAL,
    estimator TEXT,
    feature_importances TEXT
);

CREATE INDEX IF NOT EXISTS idx_model_meta_camera ON model_meta (camera_id, trained_at);
"""


class TrainingStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        directory = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(directory, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    # ------------------------------------------------------------------ plumbing

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA)
                conn.commit()
            finally:
                conn.close()

    # -------------------------------------------------------------------- writes

    def insert_sample(
        self,
        camera_id: str,
        features: Dict[str, Any],
        auto_label: str,
        timestamp: Optional[float] = None,
    ) -> int:
        """Store one feature vector with its auto-assigned label."""
        if auto_label not in LABELS:
            raise ValueError(f"invalid label {auto_label!r}, expected one of {LABELS}")
        ts = float(timestamp if timestamp is not None else time.time())
        values = [features.get(name) for name in FEATURE_COLUMNS]
        sql = (
            "INSERT INTO samples (timestamp, camera_id, "
            + ", ".join(FEATURE_COLUMNS)
            + ", auto_label, effective_label) VALUES ("
            + ", ".join(["?"] * (len(FEATURE_COLUMNS) + 4))
            + ")"
        )
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(sql, [ts, camera_id, *values, auto_label, auto_label])
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def apply_correction(
        self,
        camera_id: str,
        new_label: str,
        reason: str = "",
        timestamp: Optional[float] = None,
        window_seconds: float = 300.0,
    ) -> Dict[str, Any]:
        """Relabel every sample for ``camera_id`` within the correction window.

        Manual labels always win over auto labels (``effective_label`` mirrors
        ``manual_label`` when set), so a correction also survives future auto-labelling.
        """
        if new_label not in LABELS:
            raise ValueError(f"invalid label {new_label!r}, expected one of {LABELS}")
        ts = float(timestamp if timestamp is not None else time.time())
        start, end = ts - abs(window_seconds), ts + 60.0

        with self._lock:
            conn = self._connect()
            try:
                old_label = self._dominant_label(conn, camera_id, start, end)
                cur = conn.execute(
                    "UPDATE samples SET manual_label = ?, effective_label = ? "
                    "WHERE camera_id = ? AND timestamp BETWEEN ? AND ?",
                    (new_label, new_label, camera_id, start, end),
                )
                updated = int(cur.rowcount or 0)
                conn.execute(
                    "INSERT INTO corrections (timestamp, camera_id, old_label, new_label, reason) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (ts, camera_id, old_label, new_label, reason),
                )
                conn.commit()
                return {
                    "camera_id": camera_id,
                    "new_label": new_label,
                    "old_label": old_label,
                    "updated_samples": updated,
                    "window_seconds": abs(window_seconds),
                }
            finally:
                conn.close()

    def record_model_meta(
        self,
        camera_id: str,
        sample_count: int,
        accuracy: Optional[float],
        estimator: str,
        feature_importances: Optional[Dict[str, float]] = None,
        trained_at: Optional[float] = None,
    ) -> None:
        import json

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO model_meta "
                    "(camera_id, trained_at, sample_count, accuracy, estimator, feature_importances) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        camera_id,
                        float(trained_at if trained_at is not None else time.time()),
                        int(sample_count),
                        accuracy,
                        estimator,
                        json.dumps(feature_importances or {}),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def delete_old_samples(self, days: float) -> int:
        cutoff = time.time() - days * 86400.0
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute("DELETE FROM samples WHERE timestamp < ?", (cutoff,))
                pruned = int(cur.rowcount or 0)
                conn.execute("DELETE FROM corrections WHERE timestamp < ?", (cutoff,))
                conn.commit()
                return pruned
            finally:
                conn.close()

    # --------------------------------------------------------------------- reads

    def fetch_samples(
        self,
        camera_id: str,
        days: float = 30.0,
        max_rows: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Oldest-first rows for one camera, using the effective (manual-aware) label.

        When ``max_rows`` is set the downsampling happens in SQL so the full window is
        never pulled into Python memory.
        """
        cutoff = time.time() - days * 86400.0
        where = (
            "FROM samples WHERE camera_id = ? AND timestamp >= ? "
            "AND effective_label IS NOT NULL"
        )
        params: tuple = (camera_id, cutoff)
        with self._lock:
            conn = self._connect()
            try:
                if max_rows is None:
                    rows = conn.execute(
                        f"SELECT * {where} ORDER BY timestamp ASC", params
                    ).fetchall()
                else:
                    total = conn.execute(f"SELECT COUNT(*) {where}", params).fetchone()[0]
                    if total > max_rows:
                        # Stride inside SQLite: 30 days at 1 Hz is millions of rows and
                        # materialising them all just to subsample would cost gigabytes.
                        step = max(1, int(total) // int(max_rows))
                        rows = conn.execute(
                            f"SELECT * {where} AND (rowid % ?) = 0 "
                            "ORDER BY timestamp ASC LIMIT ?",
                            (*params, step, max_rows),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            f"SELECT * {where} ORDER BY timestamp ASC", params
                        ).fetchall()
            finally:
                conn.close()

        return [dict(row) for row in rows]

    def sample_count(self, camera_id: str, days: float = 30.0) -> int:
        cutoff = time.time() - days * 86400.0
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM samples WHERE camera_id = ? AND timestamp >= ?",
                    (camera_id, cutoff),
                ).fetchone()
                return int(row["n"]) if row else 0
            finally:
                conn.close()

    def label_counts(self, camera_id: str, days: float = 30.0) -> Dict[str, int]:
        cutoff = time.time() - days * 86400.0
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT effective_label AS label, COUNT(*) AS n FROM samples "
                    "WHERE camera_id = ? AND timestamp >= ? GROUP BY effective_label",
                    (camera_id, cutoff),
                ).fetchall()
            finally:
                conn.close()
        counts = {label: 0 for label in LABELS}
        for row in rows:
            if row["label"] in counts:
                counts[row["label"]] = int(row["n"])
        return counts

    def latest_model_meta(self, camera_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        import json

        with self._lock:
            conn = self._connect()
            try:
                if camera_id is None:
                    row = conn.execute(
                        "SELECT * FROM model_meta ORDER BY trained_at DESC LIMIT 1"
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM model_meta WHERE camera_id = ? "
                        "ORDER BY trained_at DESC LIMIT 1",
                        (camera_id,),
                    ).fetchone()
            finally:
                conn.close()
        if row is None:
            return None
        meta = dict(row)
        try:
            meta["feature_importances"] = json.loads(meta.get("feature_importances") or "{}")
        except (TypeError, ValueError):
            meta["feature_importances"] = {}
        return meta

    def recent_corrections(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM corrections ORDER BY timestamp DESC LIMIT ?", (limit,)
                ).fetchall()
            finally:
                conn.close()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------- helpers

    @staticmethod
    def _dominant_label(
        conn: sqlite3.Connection, camera_id: str, start: float, end: float
    ) -> Optional[str]:
        row = conn.execute(
            "SELECT effective_label AS label, COUNT(*) AS n FROM samples "
            "WHERE camera_id = ? AND timestamp BETWEEN ? AND ? "
            "GROUP BY effective_label ORDER BY n DESC LIMIT 1",
            (camera_id, start, end),
        ).fetchone()
        return row["label"] if row else None
