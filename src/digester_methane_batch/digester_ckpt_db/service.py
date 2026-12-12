"""SQLite WAL persistence engine with optimistic generation concurrency and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .contracts import (
    BatchKeyConflictError,
    CommitReceipt,
    GenerationSnapshot,
    OptimisticConflictError,
    RetractionEntry,
    RollbackReceipt,
    UnknownGenerationError,
)

_SCHEMA_STMTS = (
    "CREATE TABLE IF NOT EXISTS digester_meta (meta_key TEXT PRIMARY KEY, meta_val INTEGER NOT NULL)",
    (
        "CREATE TABLE IF NOT EXISTS digester_generations ("
        "generation INTEGER PRIMARY KEY, parent_generation INTEGER, epoch INTEGER NOT NULL, "
        "status TEXT NOT NULL, weights_json TEXT NOT NULL, norm_state_json TEXT NOT NULL, "
        "drift_state_json TEXT NOT NULL, reduction_digest TEXT NOT NULL, created_at_s REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS slurry_commits ("
        "commit_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL UNIQUE, "
        "payload_hash TEXT NOT NULL, generation INTEGER NOT NULL, epoch INTEGER NOT NULL, "
        "record_count INTEGER NOT NULL, reduction_json TEXT NOT NULL, status TEXT NOT NULL, "
        "created_at_s REAL NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS retracted_tanks ("
        "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, generation INTEGER NOT NULL, "
        "digester_bay TEXT NOT NULL, tank_id TEXT NOT NULL, reason TEXT NOT NULL, "
        "delta_json TEXT NOT NULL, created_at_s REAL NOT NULL)"
    ),
)


class DigesterCkptDbService:
    """Thread-safe SQLite WAL ledger for digester state checkpoints and retractions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._db_path, timeout=10.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_and_bootstrap()

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _configure_and_bootstrap(self) -> None:
        with self._lock:
            mode = "WAL" if self._db_path != ":memory:" else "MEMORY"
            self._conn.execute(f"PRAGMA journal_mode={mode}")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
        with self._write_tx() as conn:
            for stmt in _SCHEMA_STMTS:
                conn.execute(stmt)
            row = conn.execute("SELECT COUNT(*) AS cnt FROM digester_generations").fetchone()
            if row and int(row["cnt"]) == 0:
                conn.execute("INSERT OR REPLACE INTO digester_meta VALUES('active_epoch', 1)")
                conn.execute("INSERT OR REPLACE INTO digester_meta VALUES('head_generation', 0)")
                conn.execute(
                    "INSERT INTO digester_generations VALUES(0, NULL, 1, 'active', '{}', '{}', '{}', 'genesis', ?)",
                    (time.time(),),
                )

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def _get_meta(self, key: str) -> int:
        row = self._conn.execute("SELECT meta_val FROM digester_meta WHERE meta_key = ?", (key,)).fetchone()
        return int(row["meta_val"]) if row else 0

    def _row_to_snapshot(self, row: sqlite3.Row) -> GenerationSnapshot:
        parent = row["parent_generation"]
        return GenerationSnapshot(
            int(row["generation"]), int(parent) if parent is not None else None,
            int(row["epoch"]), str(row["status"]),
            json.loads(str(row["weights_json"])), json.loads(str(row["norm_state_json"])),
            json.loads(str(row["drift_state_json"])), str(row["reduction_digest"]),
            float(row["created_at_s"]),
        )

    def get_active_head(self) -> GenerationSnapshot:
        with self._lock:
            return self.get_generation(self._get_meta("head_generation"))

    def get_generation(self, generation: int) -> GenerationSnapshot:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM digester_generations WHERE generation = ?", (generation,)
            ).fetchone()
            if row is None:
                raise UnknownGenerationError(f"Generation {generation} not found")
            return self._row_to_snapshot(row)

    def current_epoch(self) -> int:
        with self._lock:
            return self._get_meta("active_epoch")

    def next_generation(self) -> int:
        """Return the generation id the next ``commit_generation`` will allocate.

        The ledger allocates ``MAX(generation)+1`` (rolled-back generations keep
        their primary-key rows), so callers that stage module state before the
        commit must use this peek instead of ``head_generation + 1``; otherwise a
        commit following a rollback would label its staged step with a generation
        that disagrees with the persisted row and trip the downstream fence.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(generation), 0) AS max_g FROM digester_generations"
            ).fetchone()
            return int(row["max_g"]) + 1

    def commit_generation(
        self, *, batch_key: str, payload_hash: str, expected_generation: int, record_count: int,
        weights_state: dict[str, Any], norm_state: dict[str, Any], drift_state: dict[str, Any],
        reduction_summary: dict[str, Any], reduction_digest: str,
    ) -> CommitReceipt:
        """Atomically persist a new generation with optimistic concurrency and idempotency."""
        with self._write_tx() as conn:
            existing = conn.execute("SELECT * FROM slurry_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != payload_hash:
                    raise BatchKeyConflictError(f"batch_key '{batch_key}' already exists with different payload hash")
                g_row = conn.execute(
                    "SELECT reduction_digest FROM digester_generations WHERE generation = ?",
                    (int(existing["generation"]),),
                ).fetchone()
                return CommitReceipt(
                    int(existing["commit_id"]), str(existing["batch_key"]), str(existing["payload_hash"]),
                    int(existing["generation"]), int(existing["epoch"]), int(existing["record_count"]),
                    True, str(g_row["reduction_digest"]) if g_row else reduction_digest,
                )

            head_gen = self._get_meta("head_generation")
            if head_gen != expected_generation:
                raise OptimisticConflictError(f"Expected generation {expected_generation}, active head is {head_gen}")
            active_epoch = self._get_meta("active_epoch")
            max_row = conn.execute("SELECT COALESCE(MAX(generation), 0) AS max_g FROM digester_generations").fetchone()
            next_gen, now = int(max_row["max_g"]) + 1, time.time()
            conn.execute(
                "INSERT INTO digester_generations VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?)",
                (
                    next_gen, head_gen, active_epoch, json.dumps(weights_state, sort_keys=True),
                    json.dumps(norm_state, sort_keys=True), json.dumps(drift_state, sort_keys=True),
                    reduction_digest, now,
                ),
            )
            cur = conn.execute(
                "INSERT INTO slurry_commits(batch_key, payload_hash, generation, epoch, record_count, reduction_json, status, created_at_s) "
                "VALUES (?, ?, ?, ?, ?, ?, 'committed', ?)",
                (batch_key, payload_hash, next_gen, active_epoch, record_count, json.dumps(reduction_summary, sort_keys=True), now),
            )
            conn.execute("UPDATE digester_meta SET meta_val = ? WHERE meta_key = 'head_generation'", (next_gen,))
            return CommitReceipt(
                int(cur.lastrowid or 0), batch_key, payload_hash, next_gen,
                active_epoch, record_count, False, reduction_digest,
            )

    def record_retraction(
        self, *, generation: int, digester_bay: str, tank_id: str, reason: str, delta_payload: dict[str, Any]
    ) -> RetractionEntry:
        """Persist a late-tank retraction entry for auditability and replay."""
        now = time.time()
        with self._write_tx() as conn:
            cur = conn.execute(
                "INSERT INTO retracted_tanks(generation, digester_bay, tank_id, reason, delta_json, created_at_s) VALUES (?, ?, ?, ?, ?, ?)",
                (generation, digester_bay, tank_id, reason, json.dumps(delta_payload, sort_keys=True), now),
            )
            return RetractionEntry(int(cur.lastrowid or 0), generation, digester_bay, tank_id, reason, delta_payload, now)

    def rollback_to_generation(self, target_generation: int) -> RollbackReceipt:
        """Atomically roll ledger head back to target_generation and increment epoch fence."""
        with self._write_tx() as conn:
            target_row = conn.execute("SELECT * FROM digester_generations WHERE generation = ?", (target_generation,)).fetchone()
            if target_row is None:
                raise UnknownGenerationError(f"Cannot roll back to unknown generation {target_generation}")
            if str(target_row["status"]) != "active":
                raise OptimisticConflictError(f"Target generation {target_generation} is not active")
            prev_head = self._get_meta("head_generation")
            if target_generation > prev_head:
                raise OptimisticConflictError(f"Target generation {target_generation} exceeds head {prev_head}")

            later = conn.execute(
                "SELECT generation FROM digester_generations WHERE generation > ? AND status = 'active' ORDER BY generation ASC",
                (target_generation,),
            ).fetchall()
            rolled_ids = tuple(int(r["generation"]) for r in later)
            conn.execute("UPDATE digester_generations SET status = 'rolled_back' WHERE generation > ? AND status = 'active'", (target_generation,))
            conn.execute("UPDATE slurry_commits SET status = 'rolled_back' WHERE generation > ? AND status = 'committed'", (target_generation,))
            new_epoch = self._get_meta("active_epoch") + 1
            conn.execute("UPDATE digester_meta SET meta_val = ? WHERE meta_key = 'active_epoch'", (new_epoch,))
            conn.execute("UPDATE digester_meta SET meta_val = ? WHERE meta_key = 'head_generation'", (target_generation,))
            refreshed = conn.execute("SELECT * FROM digester_generations WHERE generation = ?", (target_generation,)).fetchone()
            return RollbackReceipt(target_generation, prev_head, new_epoch, rolled_ids, self._row_to_snapshot(refreshed))

    def list_generations(self, active_only: bool = False) -> tuple[GenerationSnapshot, ...]:
        with self._lock:
            clause = " WHERE status = 'active'" if active_only else ""
            rows = self._conn.execute(f"SELECT * FROM digester_generations{clause} ORDER BY generation ASC").fetchall()
            return tuple(self._row_to_snapshot(r) for r in rows)

    def list_retractions(self) -> tuple[RetractionEntry, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM retracted_tanks ORDER BY retraction_id ASC").fetchall()
            return tuple(
                RetractionEntry(
                    int(r["retraction_id"]), int(r["generation"]), str(r["digester_bay"]),
                    str(r["tank_id"]), str(r["reason"]), json.loads(str(r["delta_json"])), float(r["created_at_s"]),
                )
                for r in rows
            )
