"""Unit tests for tank_shard_reduce balanced pairwise Decimal tree and retractions."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from digester_methane_batch.biogas_yield_norm import BiogasYieldNormService
from digester_methane_batch.slurry_feed_slice import SlurryFeedRecord
from digester_methane_batch.tank_shard_reduce import (
    ReductionRetractionError,
    TankShardReduceService,
    pairwise_decimal_tree_sum,
)


def _build_norm_records(count: int = 18) -> tuple:
    raw = [
        SlurryFeedRecord(
            digester_bay="bay-east" if i % 2 == 0 else "bay-west",
            tank_id=f"tank-0{(i % 3) + 1}",
            feed_seq=i + 1,
            event_ts_s=1000.0 + i * 30.0,
            volatile_solids_pct=8.5 + (i % 5) * 0.7,
            cn_ratio=19.0 + (i % 4) * 1.2,
            tank_temp_c=37.0 + (i % 3) * 0.8,
            vfa_alk_ratio=0.18 + (i % 6) * 0.03,
            methane_yield_m3_per_kg_vs=0.31 + (i % 5) * 0.015,
        )
        for i in range(count)
    ]
    norm = BiogasYieldNormService()
    return norm.fit_and_transform(raw, generation=1, epoch=1).records


class TestTankShardReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TankShardReduceService()
        self.records = _build_norm_records(18)

    def test_pairwise_tree_sum_matches_exact_precision(self) -> None:
        vals = [Decimal("1000000000000.000000000000000001"), Decimal("0.000000000000000002"), Decimal("-1000000000000.000000000000000001")]
        result = pairwise_decimal_tree_sum(vals, precision=32)
        self.assertEqual(result, Decimal("0.000000000000000002"))

    def test_single_micro_full_and_shuffled_produce_exact_identical_digest(self) -> None:
        env_full = self.svc.reduce_records(self.records)
        env_single = self.svc.reduce_sharded_batches([(r,) for r in self.records])
        env_micro = self.svc.reduce_sharded_batches(
            [self.records[i : i + 3] for i in range(0, len(self.records), 3)]
        )
        shuffled = list(self.records)
        random.Random(42).shuffle(shuffled)
        env_shuf = self.svc.reduce_records(shuffled)

        self.assertEqual(env_full.reduction_digest, env_single.reduction_digest)
        self.assertEqual(env_full.reduction_digest, env_micro.reduction_digest)
        self.assertEqual(env_full.reduction_digest, env_shuf.reduction_digest)

    def test_sharded_mapping_reduction_matches_full(self) -> None:
        shards = {
            0: self.records[0::3],
            1: self.records[1::3],
            2: self.records[2::3],
        }
        env_sharded = self.svc.reduce_sharded_batches(shards)
        env_full = self.svc.reduce_records(self.records)
        self.assertEqual(env_sharded.reduction_digest, env_full.reduction_digest)
        self.assertEqual(env_sharded.feature_sums, env_full.feature_sums)

    def test_late_tank_retraction_delta_matches_ground_truth_excluding_tank(self) -> None:
        env_all = self.svc.reduce_records(self.records)
        delta = self.svc.apply_retraction_delta(
            env_all, digester_bay="bay-east", tank_id="tank-01"
        )
        filtered = [r for r in self.records if r.tank_address != "bay-east/tank-01"]
        env_truth = self.svc.reduce_records(filtered)

        self.assertEqual(delta.updated_digest, env_truth.reduction_digest)
        self.assertEqual(delta.updated_envelope.record_count, env_truth.record_count)
        self.assertEqual(delta.updated_envelope.feature_sums, env_truth.feature_sums)
        self.assertEqual(delta.updated_envelope.target_sum, env_truth.target_sum)

    def test_retracting_missing_tank_raises_error(self) -> None:
        env_all = self.svc.reduce_records(self.records)
        with self.assertRaises(ReductionRetractionError):
            self.svc.apply_retraction_delta(
                env_all, digester_bay="bay-north", tank_id="tank-99"
            )

    def test_empty_reduction_envelope_is_safe(self) -> None:
        env = self.svc.reduce_records([])
        self.assertEqual(env.record_count, 0)
        self.assertEqual(env.tank_summaries, {})
        self.assertTrue(len(env.reduction_digest) == 64)

    def test_tank_summaries_sum_to_global_record_count(self) -> None:
        env = self.svc.reduce_records(self.records)
        total = sum(s.record_count for s in env.tank_summaries.values())
        self.assertEqual(total, env.record_count)


if __name__ == "__main__":
    unittest.main()
