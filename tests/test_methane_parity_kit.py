"""Unit tests for methane_parity_kit six-mode parity, fault-replay, and benchmark."""

from __future__ import annotations

import unittest

from digester_methane_batch.methane_parity_kit import (
    MethaneParityKitService,
    build_synthetic_digester_feed,
)


class TestMethaneParityKit(unittest.TestCase):
    def setUp(self) -> None:
        self.kit = MethaneParityKitService(shard_count=4)

    def test_six_mode_parity_achieves_exact_equality(self) -> None:
        report = self.kit.verify_six_mode_parity(seed=1517)
        self.assertTrue(report.all_equal)
        self.assertEqual(report.mismatches, ())
        self.assertEqual(len(report.modes), 6)
        modes = {m.mode for m in report.modes}
        self.assertEqual(
            modes, {"single", "micro", "full", "shuffled", "sharded", "padded"}
        )

    def test_six_mode_parity_holds_under_high_temperature_offset(self) -> None:
        feed = build_synthetic_digester_feed(18, seed=88, temp_offset_c=1_000_000.0)
        report = self.kit.verify_six_mode_parity(feed, seed=88)
        self.assertTrue(report.all_equal)
        self.assertEqual(report.modes[0].valid_count, 18)

    def test_fault_replay_passes_all_invariant_checks(self) -> None:
        report = self.kit.run_fault_replay()
        self.assertTrue(report.all_passed)
        self.assertGreaterEqual(len(report.checks), 5)
        for check in report.checks:
            self.assertTrue(check.passed, msg=f"Failed check: {check.name}: {check.detail}")

    def test_benchmark_reports_throughput_p95_and_bounded_memory(self) -> None:
        bench = self.kit.run_benchmark(items=60, batches=4)
        self.assertGreater(bench.throughput_items_per_s, 0.0)
        self.assertGreaterEqual(bench.p95_batch_latency_ms, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertTrue(bench.linear_memory_ok)

    def test_benchmark_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.kit.run_benchmark(items=0, batches=4)
        with self.assertRaises(ValueError):
            self.kit.run_benchmark(items=20, batches=0)

    def test_synthetic_feed_generator_is_deterministic_and_injects_acid_tank(self) -> None:
        f1 = build_synthetic_digester_feed(12, seed=1517, acid_tank="bay-west/tank-02")
        f2 = build_synthetic_digester_feed(12, seed=1517, acid_tank="bay-west/tank-02")
        self.assertEqual(f1, f2)
        acid_rows = [r for r in f1 if r.tank_address == "bay-west/tank-02"]
        self.assertTrue(len(acid_rows) > 0)
        self.assertTrue(all(r.vfa_alk_ratio >= 0.70 for r in acid_rows))

    def test_parity_report_serialization_contains_expected_keys(self) -> None:
        data = self.kit.verify_six_mode_parity(seed=9).to_dict()
        self.assertIn("all_equal", data)
        self.assertIn("modes", data)
        self.assertEqual(len(data["modes"]), 6)


if __name__ == "__main__":
    unittest.main()
