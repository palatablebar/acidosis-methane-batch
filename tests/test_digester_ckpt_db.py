"""Unit tests for digester_ckpt_db SQLite WAL ledger, concurrency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from digester_methane_batch.digester_ckpt_db import (
    BatchKeyConflictError,
    DigesterCkptDbService,
    OptimisticConflictError,
    UnknownGenerationError,
)


class TestDigesterCkptDb(unittest.TestCase):
    def setUp(self) -> None:
        self.db = DigesterCkptDbService(":memory:")

    def tearDown(self) -> None:
        self.db.close()

    def _commit(self, batch_key: str, payload_hash: str, expected_gen: int, digest: str = "d1"):
        return self.db.commit_generation(
            batch_key=batch_key,
            payload_hash=payload_hash,
            expected_generation=expected_gen,
            record_count=6,
            weights_state={"generation": expected_gen + 1, "epoch": 1, "step_index": expected_gen + 1, "weights": ["0", "0", "0", "0"], "bias": "0.32", "weights_digest": digest},
            norm_state={"generation": expected_gen + 1, "epoch": 1, "sample_count": 6, "is_empty": False, "medians": ["9", "20", "38", "0.2"], "scales": ["1", "1", "1", "0.1"], "constant_mask": [False, False, False, False], "calibration_digest": digest},
            drift_state={"generation": expected_gen + 1, "epoch": 1, "baseline_vfa_ratio": 0.22, "quarantined_tanks": [], "drift_alert_count": 0},
            reduction_summary={"record_count": 6},
            reduction_digest=digest,
        )

    def test_file_backed_db_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "digester.db"
            file_db = DigesterCkptDbService(path)
            try:
                self.assertEqual(file_db.journal_mode(), "wal")
                self.assertEqual(file_db.get_active_head().generation, 0)
            finally:
                file_db.close()

    def test_optimistic_concurrency_rejects_stale_expected_generation(self) -> None:
        c1 = self._commit("batch-1", "hash-1", expected_gen=0, digest="d1")
        self.assertEqual(c1.generation, 1)
        with self.assertRaises(OptimisticConflictError):
            self._commit("batch-2", "hash-2", expected_gen=0, digest="d2")

    def test_idempotent_batch_key_replay_returns_existing_commit(self) -> None:
        c1 = self._commit("batch-idemp", "hash-same", expected_gen=0, digest="d1")
        c2 = self._commit("batch-idemp", "hash-same", expected_gen=99, digest="d1")
        self.assertFalse(c1.idempotent_replay)
        self.assertTrue(c2.idempotent_replay)
        self.assertEqual(c1.commit_id, c2.commit_id)
        self.assertEqual(c1.generation, c2.generation)

    def test_conflicting_payload_hash_on_existing_batch_key_raises_error(self) -> None:
        self._commit("batch-dup", "hash-original", expected_gen=0)
        with self.assertRaises(BatchKeyConflictError):
            self._commit("batch-dup", "hash-modified", expected_gen=1)

    def test_rollback_marks_later_generations_and_increments_epoch(self) -> None:
        self._commit("b1", "h1", expected_gen=0, digest="d1")
        self._commit("b2", "h2", expected_gen=1, digest="d2")
        self._commit("b3", "h3", expected_gen=2, digest="d3")

        receipt = self.db.rollback_to_generation(1)
        self.assertEqual(receipt.target_generation, 1)
        self.assertEqual(receipt.previous_generation, 3)
        self.assertEqual(receipt.new_epoch, 2)
        self.assertEqual(receipt.rolled_back_generations, (2, 3))
        self.assertEqual(self.db.get_active_head().generation, 1)
        self.assertEqual(self.db.get_generation(2).status, "rolled_back")

    def test_rollback_to_unknown_or_inactive_generation_fails(self) -> None:
        self._commit("b1", "h1", expected_gen=0)
        self._commit("b2", "h2", expected_gen=1)
        self.db.rollback_to_generation(1)

        with self.assertRaises(UnknownGenerationError):
            self.db.rollback_to_generation(99)
        with self.assertRaises(OptimisticConflictError):
            self.db.rollback_to_generation(2)

    def test_late_tank_retraction_persisted_and_listed(self) -> None:
        self._commit("b1", "h1", expected_gen=0)
        entry = self.db.record_retraction(
            generation=1,
            digester_bay="bay-west",
            tank_id="tank-02",
            reason="vfa_spike",
            delta_payload={"retracted_count": 3},
        )
        self.assertEqual(entry.retraction_id, 1)
        retractions = self.db.list_retractions()
        self.assertEqual(len(retractions), 1)
        self.assertEqual(retractions[0].tank_id, "tank-02")


if __name__ == "__main__":
    unittest.main()
