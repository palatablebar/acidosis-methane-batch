"""Unit tests for biogas_yield_norm median-anchored scaling and rollback fencing."""

from __future__ import annotations

import unittest
from decimal import Decimal

from digester_methane_batch.biogas_yield_norm import (
    BiogasYieldNormService,
    NormFenceError,
)
from digester_methane_batch.slurry_feed_slice import SlurryFeedRecord


def _sample_records(temp_offset: float = 0.0, vs_offset: float = 0.0) -> list[SlurryFeedRecord]:
    specs = [
        ("bay-east", "tank-01", 1, 8.0, 18.0, 36.5, 0.20, 0.31),
        ("bay-east", "tank-01", 2, 9.5, 20.5, 37.5, 0.24, 0.34),
        ("bay-west", "tank-02", 3, 11.0, 22.0, 38.5, 0.26, 0.37),
        ("bay-west", "tank-02", 4, 12.5, 24.5, 39.5, 0.30, 0.39),
    ]
    return [
        SlurryFeedRecord(
            digester_bay=b,
            tank_id=t,
            feed_seq=seq,
            event_ts_s=1000.0 + seq * 10.0,
            volatile_solids_pct=vs + vs_offset,
            cn_ratio=cn,
            tank_temp_c=temp + temp_offset,
            vfa_alk_ratio=vfa,
            methane_yield_m3_per_kg_vs=yld,
        )
        for b, t, seq, vs, cn, temp, vfa, yld in specs
    ]


class TestBiogasYieldNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = BiogasYieldNormService()

    def test_large_offset_shift_invariance_avoids_cancellation(self) -> None:
        base = _sample_records(temp_offset=0.0, vs_offset=0.0)
        shifted = _sample_records(temp_offset=1_000_000.0, vs_offset=1_000_000.0)
        out_base = self.svc.fit_and_transform(base, generation=1, epoch=1, commit_state=False)
        out_shift = self.svc.fit_and_transform(shifted, generation=1, epoch=1, commit_state=False)
        self.assertEqual(out_base.feature_checksum, out_shift.feature_checksum)
        self.assertEqual(out_base.calibration.scales, out_shift.calibration.scales)

    def test_zero_variance_feature_guarded_without_nan_or_divzero(self) -> None:
        rows = [
            SlurryFeedRecord("bay-east", "tank-01", i, 100.0 + i, 10.0, 20.0, 38.0, 0.25, 0.35)
            for i in range(1, 5)
        ]
        out = self.svc.fit_and_transform(rows, generation=1, epoch=1)
        self.assertEqual(out.calibration.constant_mask, (True, True, True, True))
        for rec in out.records:
            self.assertEqual(rec.normalized_features, (Decimal("0"),) * 4)

    def test_empty_tank_input_returns_safe_empty_calibration(self) -> None:
        out = self.svc.fit_and_transform([], generation=1, epoch=1)
        self.assertTrue(out.calibration.is_empty)
        self.assertEqual(out.calibration.sample_count, 0)
        self.assertEqual(len(out.records), 0)

    def test_permutation_invariance_of_calibration_and_features(self) -> None:
        rows = _sample_records()
        out_fwd = self.svc.fit_and_transform(rows, generation=1, epoch=1, commit_state=False)
        out_rev = self.svc.fit_and_transform(
            list(reversed(rows)), generation=1, epoch=1, commit_state=False
        )
        self.assertEqual(out_fwd.calibration.calibration_digest, out_rev.calibration.calibration_digest)
        self.assertEqual(out_fwd.feature_checksum, out_rev.feature_checksum)

    def test_single_record_has_zero_scale_guard(self) -> None:
        rows = _sample_records()[:1]
        out = self.svc.fit_and_transform(rows, generation=1, epoch=1)
        self.assertTrue(all(out.calibration.constant_mask))
        self.assertEqual(out.records[0].normalized_features, (Decimal("0"),) * 4)

    def test_rollback_restores_previous_calibration_and_fences_stale_epoch(self) -> None:
        rows1 = _sample_records(temp_offset=0.0)
        rows2 = _sample_records(temp_offset=12.0)
        out1 = self.svc.fit_and_transform(rows1, generation=1, epoch=1)
        snap1 = self.svc.export_state()
        self.svc.fit_and_transform(rows2, generation=2, epoch=1)
        restored = self.svc.reset_to_snapshot(
            target_generation=1, new_epoch=2, norm_state=snap1
        )
        self.assertEqual(restored.calibration_digest, out1.calibration.calibration_digest)
        self.assertEqual(self.svc.active_epoch, 2)
        with self.assertRaises(NormFenceError):
            self.svc.fit_calibration(rows2, generation=2, epoch=1)

    def test_transform_with_fixed_calibration_is_deterministic(self) -> None:
        rows = _sample_records()
        cal = self.svc.fit_calibration(rows, generation=1, epoch=1)
        o1 = self.svc.transform_records(rows, cal)
        o2 = self.svc.transform_records(list(reversed(rows)), cal)
        self.assertEqual(o1.feature_checksum, o2.feature_checksum)


if __name__ == "__main__":
    unittest.main()
