"""Unit tests for methanogen_step micro-batch accumulation, clipping, and rollback wiping."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from digester_methane_batch.biogas_yield_norm import BiogasYieldNormService
from digester_methane_batch.methanogen_step import (
    GenerationFenceError,
    MethanogenStepConfig,
    MethanogenStepService,
)
from digester_methane_batch.slurry_feed_slice import SlurryFeedRecord


def _norm_batch(count: int = 12, high_target: bool = False) -> tuple:
    raw = [
        SlurryFeedRecord(
            digester_bay="bay-east" if i % 2 == 0 else "bay-west",
            tank_id=f"tank-0{(i % 2) + 1}",
            feed_seq=i + 1,
            event_ts_s=1000.0 + i * 20.0,
            volatile_solids_pct=9.0 + i * 0.4,
            cn_ratio=19.0 + (i % 4) * 1.1,
            tank_temp_c=37.5 + (i % 3) * 0.5,
            vfa_alk_ratio=0.20 + (i % 5) * 0.02,
            methane_yield_m3_per_kg_vs=(45.0 if high_target else 0.34 + i * 0.008),
        )
        for i in range(count)
    ]
    return BiogasYieldNormService().fit_and_transform(raw, generation=1, epoch=1).records


class TestMethanogenStep(unittest.TestCase):
    def test_single_micro_full_and_shuffled_produce_exact_same_weights(self) -> None:
        recs = _norm_batch(12)
        svc_full = MethanogenStepService()
        svc_full.stage_micro_batch(recs, generation=0, epoch=1)
        r_full = svc_full.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)

        svc_micro = MethanogenStepService()
        for i in range(0, len(recs), 3):
            svc_micro.stage_micro_batch(recs[i : i + 3], generation=0, epoch=1)
        r_micro = svc_micro.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)

        svc_single = MethanogenStepService()
        shuffled = list(recs)
        random.Random(19).shuffle(shuffled)
        for item in shuffled:
            svc_single.stage_micro_batch([item], generation=0, epoch=1)
        r_single = svc_single.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)

        self.assertEqual(r_full.weights.weights_digest, r_micro.weights.weights_digest)
        self.assertEqual(r_full.weights.weights_digest, r_single.weights.weights_digest)
        self.assertEqual(svc_full.predict_batch(recs), svc_single.predict_batch(recs))

    def test_l2_gradient_clipping_engages_on_extreme_targets(self) -> None:
        recs = _norm_batch(8, high_target=True)
        svc = MethanogenStepService(MethanogenStepConfig(gradient_clip_norm=Decimal("1.0")))
        svc.stage_micro_batch(recs, generation=0, epoch=1)
        receipt = svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
        self.assertTrue(receipt.clipped)
        self.assertGreater(Decimal(receipt.raw_grad_norm), Decimal("1.0"))

    def test_exponential_decay_learning_rate_decreases_across_steps(self) -> None:
        recs = _norm_batch(10)
        svc = MethanogenStepService(
            MethanogenStepConfig(base_learning_rate=Decimal("0.1"), decay_rate=Decimal("0.8"))
        )
        svc.stage_micro_batch(recs[:5], generation=0, epoch=1)
        u1 = svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
        svc.stage_micro_batch(recs[5:], generation=1, epoch=1)
        u2 = svc.commit_staged_step(expected_generation=1, target_generation=2, epoch=1)
        self.assertGreater(Decimal(u1.effective_lr), Decimal(u2.effective_lr))

    def test_rollback_atomically_wipes_staged_buffer_and_restores_weights(self) -> None:
        recs = _norm_batch(10)
        svc = MethanogenStepService()
        svc.stage_micro_batch(recs[:5], generation=0, epoch=1)
        u1 = svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
        snap1 = svc.export_state()

        svc.stage_micro_batch(recs[5:8], generation=1, epoch=1)
        self.assertEqual(svc.staged_count, 3)

        restored = svc.rollback_to_snapshot(
            target_generation=1, new_epoch=2, weights_state=snap1
        )
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(restored.weights_digest, u1.weights.weights_digest)
        self.assertEqual(svc.active_epoch, 2)

    def test_stale_generation_and_epoch_fencing_rejects_updates(self) -> None:
        recs = _norm_batch(6)
        svc = MethanogenStepService()
        svc.stage_micro_batch(recs, generation=0, epoch=1)
        svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
        with self.assertRaises(GenerationFenceError):
            svc.stage_micro_batch(recs[:2], generation=0, epoch=1)
        with self.assertRaises(GenerationFenceError):
            svc.stage_micro_batch(recs[:2], generation=1, epoch=2)

    def test_empty_staged_commit_advances_generation_without_mutating_weights(self) -> None:
        svc = MethanogenStepService()
        before = svc.current_weights().weights_digest
        receipt = svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
        self.assertEqual(receipt.sample_count, 0)
        self.assertEqual(receipt.weights.weights_digest, before)
        self.assertEqual(svc.active_generation, 1)

    def test_config_validation_rejects_invalid_hyperparameters(self) -> None:
        with self.assertRaises(ValueError):
            MethanogenStepConfig(base_learning_rate=Decimal("0")).validate()
        with self.assertRaises(ValueError):
            MethanogenStepConfig(decay_rate=Decimal("1.5")).validate()


if __name__ == "__main__":
    unittest.main()
