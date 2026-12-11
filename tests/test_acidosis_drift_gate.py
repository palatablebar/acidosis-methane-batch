"""Unit tests for acidosis_drift_gate overflow-safe weighting, quarantine, and fencing."""

from __future__ import annotations

import math
import unittest

from digester_methane_batch.acidosis_drift_gate import (
    AcidosisDriftConfig,
    AcidosisDriftGateService,
    AcidosisFenceError,
    compute_max_shifted_weights,
)
from digester_methane_batch.biogas_yield_norm import BiogasYieldNormService
from digester_methane_batch.slurry_feed_slice import SlurryFeedRecord
from digester_methane_batch.tank_shard_reduce import TankShardReduceService


def _make_envelope(tank_vfas: dict[str, float]):
    rows: list[SlurryFeedRecord] = []
    seq = 1
    for addr, vfa in sorted(tank_vfas.items()):
        bay, tank = addr.split("/")
        for rep in range(3):
            rows.append(
                SlurryFeedRecord(
                    digester_bay=bay,
                    tank_id=tank,
                    feed_seq=seq,
                    event_ts_s=1000.0 + seq * 10.0,
                    volatile_solids_pct=9.5 + rep * 0.3,
                    cn_ratio=20.0 + rep * 0.5,
                    tank_temp_c=38.0 + rep * 0.2,
                    vfa_alk_ratio=vfa,
                    methane_yield_m3_per_kg_vs=0.34,
                )
            )
            seq += 1
    norm = BiogasYieldNormService().fit_and_transform(rows, generation=1, epoch=1)
    return TankShardReduceService().reduce_records(norm.records)


class TestAcidosisDriftGate(unittest.TestCase):
    def test_extreme_scores_never_overflow_or_underflow_weights(self) -> None:
        weights_hi = compute_max_shifted_weights([1200.0, 1199.0, -1200.0])
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights_hi))
        self.assertAlmostEqual(sum(weights_hi), 1.0, places=12)

        weights_lo = compute_max_shifted_weights([-1500.0, -1501.0, -1502.0])
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights_lo))
        self.assertAlmostEqual(sum(weights_lo), 1.0, places=12)

    def test_nonfinite_score_rejected_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            compute_max_shifted_weights([1.0, float("nan"), 2.0])

    def test_acidifying_tank_exceeding_vfa_threshold_is_quarantined(self) -> None:
        env = _make_envelope(
            {
                "bay-east/tank-01": 0.22,
                "bay-east/tank-02": 0.24,
                "bay-west/tank-01": 0.78,
            }
        )
        svc = AcidosisDriftGateService()
        verdict = svc.evaluate_envelope(env, tank_mean_residuals={}, generation=1, epoch=1)
        self.assertEqual(verdict.status, "quarantined")
        self.assertEqual(verdict.quarantined_tanks, ("bay-west/tank-01",))
        self.assertLess(verdict.clean_mean_vfa, 0.30)

    def test_robust_outlier_tank_quarantined_even_below_hard_threshold(self) -> None:
        env = _make_envelope(
            {
                "bay-east/tank-01": 0.20,
                "bay-east/tank-02": 0.21,
                "bay-west/tank-01": 0.205,
                "bay-west/tank-02": 0.215,
                "bay-west/tank-03": 0.50,
            }
        )
        svc = AcidosisDriftGateService(
            AcidosisDriftConfig(vfa_quarantine_threshold=0.60, robust_outlier_z=3.0)
        )
        verdict = svc.evaluate_envelope(env, tank_mean_residuals={}, generation=1, epoch=1)
        self.assertIn("bay-west/tank-03", verdict.quarantined_tanks)

    def test_cross_batch_vfa_shift_triggers_drift_alert(self) -> None:
        env1 = _make_envelope({"bay-east/tank-01": 0.20, "bay-west/tank-01": 0.22})
        env2 = _make_envelope({"bay-east/tank-01": 0.41, "bay-west/tank-01": 0.43})
        svc = AcidosisDriftGateService(AcidosisDriftConfig(drift_alert_delta=0.12))
        v1 = svc.evaluate_envelope(env1, tank_mean_residuals={}, generation=1, epoch=1)
        v2 = svc.evaluate_envelope(env2, tank_mean_residuals={}, generation=2, epoch=1)
        self.assertEqual(v1.status, "nominal")
        self.assertTrue(v2.drift_detected)
        self.assertEqual(v2.status, "drift_alert")

    def test_rollback_restores_baseline_and_fences_stale_epoch(self) -> None:
        env1 = _make_envelope({"bay-east/tank-01": 0.20, "bay-west/tank-01": 0.22})
        env2 = _make_envelope({"bay-east/tank-01": 0.30, "bay-west/tank-01": 0.32})
        svc = AcidosisDriftGateService()
        svc.evaluate_envelope(env1, tank_mean_residuals={}, generation=1, epoch=1)
        snap1 = svc.export_state()
        svc.evaluate_envelope(env2, tank_mean_residuals={}, generation=2, epoch=1)
        restored = svc.reset_to_snapshot(
            target_generation=1, new_epoch=2, drift_state=snap1
        )
        self.assertAlmostEqual(restored.baseline_vfa_ratio or 0.0, 0.21, places=4)
        with self.assertRaises(AcidosisFenceError):
            svc.evaluate_envelope(env2, tank_mean_residuals={}, generation=2, epoch=1)

    def test_empty_envelope_handled_safely(self) -> None:
        env = TankShardReduceService().reduce_records([])
        svc = AcidosisDriftGateService()
        verdict = svc.evaluate_envelope(env, tank_mean_residuals={}, generation=1, epoch=1)
        self.assertEqual(verdict.status, "empty")
        self.assertEqual(verdict.tank_assessments, ())


if __name__ == "__main__":
    unittest.main()
