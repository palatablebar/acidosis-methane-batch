"""Unit tests for slurry_feed_slice causal cutoff, sentinel filtering, and canonical sharding."""

from __future__ import annotations

import math
import unittest

from digester_methane_batch.slurry_feed_slice import (
    CanonicalFeedKey,
    SlurryFeedRecord,
    SlurryFeedSliceService,
    SlurrySlicePolicy,
    assign_canonical_shard,
)


def _rec(
    bay: str = "bay-east",
    tank: str = "tank-01",
    seq: int = 1,
    ts: float = 1000.0,
    vs: float = 9.5,
    cn: float = 21.0,
    temp: float = 38.0,
    vfa: float = 0.22,
    yld: float = 0.35,
    pad: bool = False,
) -> SlurryFeedRecord:
    return SlurryFeedRecord(
        digester_bay=bay,
        tank_id=tank,
        feed_seq=seq,
        event_ts_s=ts,
        volatile_solids_pct=vs,
        cn_ratio=cn,
        tank_temp_c=temp,
        vfa_alk_ratio=vfa,
        methane_yield_m3_per_kg_vs=yld,
        is_flush_padding=pad,
    )


class TestSlurryFeedSlice(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SlurryFeedSliceService(
            SlurrySlicePolicy(causal_cutoff_ts_s=2000.0, shard_count=4)
        )

    def test_causal_cutoff_blocks_future_retention_rows(self) -> None:
        rows = [_rec(seq=1, ts=1999.0), _rec(seq=2, ts=2000.0), _rec(seq=3, ts=2000.1)]
        bundle = self.svc.slice_records(rows)
        self.assertEqual(bundle.stats.valid_count, 2)
        self.assertEqual(bundle.stats.dropped_future, 1)
        self.assertEqual([r.feed_seq for r in bundle.valid_records], [1, 2])

    def test_flush_padding_rows_isolated_from_valid_output(self) -> None:
        rows = [_rec(seq=1, pad=False), _rec(seq=2, pad=True), _rec(seq=3, pad=True)]
        bundle = self.svc.slice_records(rows)
        self.assertEqual(bundle.stats.valid_count, 1)
        self.assertEqual(bundle.stats.dropped_padding, 2)

    def test_nonfinite_and_sentinel_values_rejected(self) -> None:
        rows = [
            _rec(seq=1, vs=math.nan),
            _rec(seq=2, temp=math.inf),
            _rec(seq=3, vfa=-999.0),
            _rec(seq=4, cn=99999.0),
            _rec(seq=5, vs=10.2),
        ]
        bundle = self.svc.slice_records(rows)
        self.assertEqual(bundle.stats.valid_count, 1)
        self.assertEqual(bundle.stats.dropped_nonfinite, 2)
        self.assertEqual(bundle.stats.dropped_sentinel, 2)
        self.assertEqual(bundle.valid_records[0].feed_seq, 5)

    def test_canonical_sorting_and_deduplication_are_permutation_invariant(self) -> None:
        rows = [
            _rec(bay="bay-west", tank="tank-02", seq=2, yld=0.31),
            _rec(bay="bay-east", tank="tank-01", seq=1, yld=0.34),
            _rec(bay="bay-east", tank="tank-01", seq=1, yld=0.40),
            _rec(bay="bay-east", tank="tank-02", seq=1, yld=0.33),
        ]
        b1 = self.svc.slice_records(rows)
        b2 = self.svc.slice_records(list(reversed(rows)))
        self.assertEqual(b1.valid_records, b2.valid_records)
        self.assertEqual(b1.stats.dropped_duplicate, 1)

    def test_deterministic_shard_assignment_matches_canonical_key(self) -> None:
        k1 = CanonicalFeedKey("bay-east", "tank-01", 42)
        shard_a = assign_canonical_shard(k1, 4)
        shard_b = assign_canonical_shard(k1, 4)
        self.assertEqual(shard_a, shard_b)
        self.assertTrue(0 <= shard_a < 4)

    def test_merge_slice_bundles_equals_single_pass(self) -> None:
        rows = [_rec(seq=i, ts=1000.0 + i) for i in range(1, 9)]
        left = self.svc.slice_records(rows[:4])
        right = self.svc.slice_records(rows[4:])
        merged = self.svc.merge_slice_bundles([right, left])
        direct = self.svc.slice_records(rows)
        self.assertEqual(merged.valid_records, direct.valid_records)
        self.assertEqual(merged.shards, direct.shards)

    def test_policy_validation_and_negative_yield_filter(self) -> None:
        with self.assertRaises(ValueError):
            SlurrySlicePolicy(min_retention_ts_s=3000.0, causal_cutoff_ts_s=2000.0).validate()
        bundle = self.svc.slice_records([_rec(seq=1, yld=-0.05), _rec(seq=2, yld=0.3)])
        self.assertEqual(bundle.stats.dropped_invalid_yield, 1)
        self.assertEqual(bundle.stats.valid_count, 1)


if __name__ == "__main__":
    unittest.main()
