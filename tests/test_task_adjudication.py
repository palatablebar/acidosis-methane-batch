"""Regression tests for the acidosis-incident adjudication ruling.

These tests lock the four operational guarantees from the task statement through
the shipped public surface:

* acidified/quarantined tanks never distort the formal weights via the commit
  channel (and the HTTP dispatcher);
* tiered sample-sufficiency policy continues healthy settlement or freezes the
  model instead of shutting the whole zone;
* partitioned batch settlement under constant/offset/constant-CN regimes is
  bit-exact equal to direct settlement;
* rollback reconciliation stays equivalent and fence-consistent, including a
  recommit after rollback and a WAL file reopen;
* the adjudication harness itself returns RULED_PASS within relaxed test caps.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from digester_methane_batch.adjudication import run_adjudication
from digester_methane_batch.cli import main as cli_main
from digester_methane_batch.http_api import DigesterHttpDispatcher
from digester_methane_batch.methane_parity_kit import (
    MethaneParityKitService,
    build_synthetic_digester_feed,
)
from digester_methane_batch.biogas_yield_norm import BiogasYieldNormService
from digester_methane_batch.methanogen_step import MethanogenStepService
from digester_methane_batch.pipeline import DigesterMethanePipeline, DigesterPipelineConfig
from digester_methane_batch.slurry_feed_slice import SlurryFeedRecord

ACID_ADDR = "bay-west/tank-02"


def direct_weights_digest(records) -> str:
    """Canonical single-shot service settlement oracle."""
    norm_out = BiogasYieldNormService().fit_and_transform(list(records), generation=1, epoch=1)
    step = MethanogenStepService()
    step.stage_micro_batch(norm_out.records, generation=0, epoch=1)
    receipt = step.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
    return receipt.weights.weights_digest


def acid_only_feed() -> list[SlurryFeedRecord]:
    rows: list[SlurryFeedRecord] = []
    seq = 1
    for addr, count, vfa in (
        ("bay-east/tank-01", 4, 0.81),
        ("bay-west/tank-01", 4, 0.77),
    ):
        bay, tank = addr.split("/")
        for _ in range(count):
            rows.append(
                SlurryFeedRecord(
                    digester_bay=bay,
                    tank_id=tank,
                    feed_seq=seq,
                    event_ts_s=1_700_000_000.0 + seq * 60.0,
                    volatile_solids_pct=9.2,
                    cn_ratio=21.0,
                    tank_temp_c=38.1,
                    vfa_alk_ratio=vfa,
                    methane_yield_m3_per_kg_vs=0.25,
                )
            )
            seq += 1
    return rows


class TestAcidRoutingThroughCommitChannel(unittest.TestCase):
    def test_routed_commit_equals_direct_settlement_on_gate_clean_rows(self) -> None:
        feed = build_synthetic_digester_feed(36, seed=1517, acid_tank=ACID_ADDR)
        pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            result = pipeline.commit_batch(batch_key="route-all", raw_records=feed)
        finally:
            pipeline.close()

        routing = result["settlement_routing"]
        self.assertEqual(routing["mode"], "quarantined_continue")
        self.assertIn(ACID_ADDR, routing["quarantined_tanks"])
        acid_count = sum(1 for row in feed if row.tank_address == ACID_ADDR)
        self.assertEqual(routing["excluded_record_count"], acid_count)
        self.assertEqual(result["drift_gate"]["quarantined_tanks"], [ACID_ADDR])

        clean = [
            row
            for row in feed
            if row.tank_address not in set(routing["quarantined_tanks"])
        ]
        self.assertEqual(
            result["step"]["weights"]["weights_digest"],
            direct_weights_digest(clean),
        )
        # The formal reduction digest is the cached gate-clean envelope digest.
        cached_formal = pipeline._formal_envelopes[result["commit"]["generation"]]  # noqa: SLF001
        self.assertEqual(result["formal_reduction_digest"], cached_formal.reduction_digest)

    def test_http_commit_channel_applies_same_quarantine_routing(self) -> None:
        feed = build_synthetic_digester_feed(24, seed=1517, acid_tank=ACID_ADDR)
        pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            dispatcher = DigesterHttpDispatcher(pipeline)
            body = json.dumps(
                {
                    "batch_key": "http-route",
                    "records": [row.to_dict() for row in feed],
                    "expected_generation": 0,
                }
            ).encode("utf-8")
            code, payload = dispatcher.dispatch("POST", "/api/v1/digesters/commit", body)
            self.assertEqual(code, 200, payload)
            self.assertIn(ACID_ADDR, payload["settlement_routing"]["quarantined_tanks"])

            health_code, health = dispatcher.dispatch("GET", "/healthz", b"")
            self.assertEqual(health_code, 200)
            self.assertEqual(health["head_generation"], 1)

            clean = [row for row in feed if row.tank_address != ACID_ADDR]
            self.assertEqual(
                payload["step"]["weights"]["weights_digest"],
                direct_weights_digest(clean),
            )
        finally:
            pipeline.close()

    def test_canonical_seed_full_feed_matches_healthy_only_pipeline(self) -> None:
        feed = build_synthetic_digester_feed(24, seed=1517, acid_tank=ACID_ADDR)
        routed = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        healthy = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            routed_result = routed.commit_batch(batch_key="full", raw_records=feed)
            healthy_rows = [row for row in feed if row.tank_address != ACID_ADDR]
            healthy_result = healthy.commit_batch(batch_key="healthy", raw_records=healthy_rows)
        finally:
            routed.close()
            healthy.close()
        self.assertEqual(
            routed_result["step"]["weights"]["weights_digest"],
            healthy_result["step"]["weights"]["weights_digest"],
        )
        self.assertEqual(
            routed_result["normalization"]["feature_checksum"],
            healthy_result["normalization"]["feature_checksum"],
        )

    def test_routing_disabled_reproduces_contaminated_direct_model(self) -> None:
        feed = build_synthetic_digester_feed(24, seed=1517, acid_tank=ACID_ADDR)
        pipeline = DigesterMethanePipeline(
            DigesterPipelineConfig(db_path=":memory:", acid_quarantine_routing=False)
        )
        try:
            result = pipeline.commit_batch(batch_key="naive", raw_records=feed)
        finally:
            pipeline.close()
        self.assertEqual(result["settlement_routing"]["mode"], "routing_disabled")
        self.assertEqual(
            result["step"]["weights"]["weights_digest"],
            direct_weights_digest(feed),
        )

    def test_all_tanks_acidified_freezes_model_but_service_stays_up(self) -> None:
        feed = acid_only_feed()
        pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            before = pipeline.query_state()["weights"]["weights_digest"]
            result = pipeline.commit_batch(batch_key="all-acid", raw_records=feed)
            after_state = pipeline.query_state()
            code, health = DigesterHttpDispatcher(pipeline).dispatch("GET", "/healthz", b"")
        finally:
            pipeline.close()
        self.assertEqual(result["settlement_routing"]["mode"], "all_quarantined_hold")
        self.assertEqual(result["step"]["sample_count"], 0)
        self.assertEqual(after_state["weights"]["weights_digest"], before)
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["head_generation"], 1)
        self.assertEqual(
            set(result["drift_gate"]["quarantined_tanks"]),
            {"bay-east/tank-01", "bay-west/tank-01"},
        )

    def test_thin_healthy_support_hold_threshold_freezes_weights(self) -> None:
        feed = build_synthetic_digester_feed(12, seed=1517, acid_tank=ACID_ADDR)
        pipeline = DigesterMethanePipeline(
            DigesterPipelineConfig(db_path=":memory:", min_formal_samples=10_000)
        )
        try:
            before = pipeline.query_state()["weights"]["weights_digest"]
            result = pipeline.commit_batch(batch_key="thin", raw_records=feed)
            after = pipeline.query_state()["weights"]["weights_digest"]
        finally:
            pipeline.close()
        self.assertEqual(result["settlement_routing"]["mode"], "thin_sample_hold")
        self.assertEqual(result["step"]["sample_count"], 0)
        self.assertEqual(after, before)


class TestBatchDirectEquivalence(unittest.TestCase):
    def setUp(self) -> None:
        self.kit = MethaneParityKitService(shard_count=4)

    def test_partitioned_settlement_equals_direct_for_edge_regimes(self) -> None:
        const_cn = [
            type(row)(**{**row.to_dict(), "cn_ratio": 22.0})
            for row in build_synthetic_digester_feed(24, seed=1517)
        ]
        regimes = (
            ("steady", build_synthetic_digester_feed(24, seed=1517)),
            (
                "large_temp_offset",
                build_synthetic_digester_feed(24, seed=1517, temp_offset_c=1_000_000.0),
            ),
            ("constant_cn", const_cn),
        )
        for scenario, feed in regimes:
            with self.subTest(scenario=scenario):
                report = self.kit.verify_batch_settlement_equivalence(
                    feed, partitions=4, scenario=scenario
                )
                self.assertTrue(report.all_equal, msg=report.to_dict())
                self.assertEqual(report.direct_weights_digest, report.partitioned_weights_digest)
                self.assertEqual(
                    report.direct_reduction_digest, report.partitioned_reduction_digest
                )
                self.assertEqual(len(report.partition_accounts), 4)

    def test_window_settlement_matches_single_direct_commit(self) -> None:
        feed = build_synthetic_digester_feed(24, seed=1517)
        window_pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        direct_pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            window = window_pipeline.settle_batch_window(
                window_key="window-1",
                batches=[feed[:12], feed[12:]],
                expected_generation=0,
            )
            direct = direct_pipeline.commit_batch(
                batch_key="direct-union", raw_records=feed, expected_generation=0
            )
        finally:
            window_pipeline.close()
            direct_pipeline.close()
        self.assertEqual(window["window_partition_count"], 2)
        self.assertEqual(len(window["window_accounts"]), 2)
        self.assertTrue(all(account["reduction_digest"] for account in window["window_accounts"]))
        self.assertEqual(
            window["step"]["weights"]["weights_digest"],
            direct["step"]["weights"]["weights_digest"],
        )
        self.assertEqual(
            window["normalization"]["feature_checksum"],
            direct["normalization"]["feature_checksum"],
        )
        self.assertEqual(
            window["formal_reduction_digest"], direct["formal_reduction_digest"]
        )

    def test_tank_aligned_zone_partitions_match_direct_and_route_acid(self) -> None:
        feed = build_synthetic_digester_feed(24, seed=1517, acid_tank=ACID_ADDR)
        addresses = sorted({row.tank_address for row in feed})
        tank_batches = [[row for row in feed if row.tank_address == addr] for addr in addresses]
        window_pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        direct_pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            window = window_pipeline.settle_batch_window(
                window_key="by-tank-zone",
                batches=tank_batches,
                expected_generation=0,
            )
            direct = direct_pipeline.commit_batch(
                batch_key="direct-union-tanks", raw_records=feed, expected_generation=0
            )
        finally:
            window_pipeline.close()
            direct_pipeline.close()
        self.assertEqual(window["window_partition_count"], len(addresses))
        self.assertTrue(all(account["valid_count"] > 0 for account in window["window_accounts"]))
        self.assertEqual(
            window["step"]["weights"]["weights_digest"],
            direct["step"]["weights"]["weights_digest"],
        )
        self.assertEqual(window["settlement_routing"]["quarantined_tanks"], [ACID_ADDR])


class TestRollbackReconciliation(unittest.TestCase):
    def test_recommit_after_rollback_is_fence_aligned_and_numeric_equivalent(self) -> None:
        feed = build_synthetic_digester_feed(24, seed=1517, acid_tank=ACID_ADDR)
        pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        reference = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            pipeline.commit_batch(batch_key="rb-b1", raw_records=feed[:12], expected_generation=0)
            pipeline.commit_batch(batch_key="rb-b2", raw_records=feed[12:], expected_generation=1)
            rollback = pipeline.rollback_version(1)
            self.assertEqual(rollback["new_epoch"], 2)
            self.assertEqual(rollback["rolled_back_generations"], [2])
            self.assertEqual(pipeline.query_state()["head_generation"], 1)
            w1_restored = pipeline.query_state()["weights"]["weights_digest"]

            reconciled = pipeline.commit_batch(
                batch_key="rb-b2-reconciled", raw_records=feed[12:], expected_generation=1
            )
            head = pipeline.query_state()["head_generation"]
            self.assertEqual(reconciled["commit"]["generation"], head)
            self.assertEqual(reconciled["step"]["generation"], head)
            reconciled_digest = reconciled["step"]["weights"]["weights_digest"]

            ref_b1 = reference.commit_batch(
                batch_key="ref-b1", raw_records=feed[:12], expected_generation=0
            )
            ref_b2 = reference.commit_batch(
                batch_key="ref-b2", raw_records=feed[12:], expected_generation=1
            )
            self.assertEqual(ref_b1["step"]["weights"]["weights_digest"], w1_restored)
            self.assertEqual(ref_b2["step"]["weights"]["weights_digest"], reconciled_digest)
        finally:
            pipeline.close()
            reference.close()

    def test_file_backed_wal_reopen_restores_head_and_accepts_commit(self) -> None:
        feed = build_synthetic_digester_feed(18, seed=1517, acid_tank=ACID_ADDR)
        with tempfile.TemporaryDirectory(prefix="digester-test-") as tmpdir:
            db_path = str(Path(tmpdir) / "ledger.db")
            pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=db_path))
            try:
                pipeline.commit_batch(batch_key="f-b1", raw_records=feed[:9], expected_generation=0)
                pipeline.commit_batch(batch_key="f-b2", raw_records=feed[9:], expected_generation=1)
                pipeline.rollback_version(1)
                reconciled = pipeline.commit_batch(
                    batch_key="f-b2-reconciled", raw_records=feed[9:], expected_generation=1
                )
                reopened_head = reconciled["commit"]["generation"]
            finally:
                pipeline.close()

            reopened = DigesterMethanePipeline(DigesterPipelineConfig(db_path=db_path))
            try:
                state = reopened.query_state()
                self.assertEqual(state["head_generation"], reopened_head)
                snapshot = reopened._ledger.get_active_head()  # noqa: SLF001
                self.assertEqual(
                    state["weights"]["weights_digest"],
                    snapshot.weights_state["weights_digest"],
                )
                follow_up = reopened.commit_batch(
                    batch_key="f-b3-reopen",
                    raw_records=feed[:6],
                    expected_generation=state["head_generation"],
                )
                self.assertEqual(
                    follow_up["commit"]["generation"],
                    reopened.query_state()["head_generation"],
                )
                self.assertEqual(reopened._ledger.journal_mode(), "wal")  # noqa: SLF001
            finally:
                reopened.close()


class TestAdjudicationHarnessAndCli(unittest.TestCase):
    def test_report_passes_all_guarantees_at_small_load(self) -> None:
        report = run_adjudication(
            seed=1517, items=160, batches=4, latency_cap_ms=2000.0, memory_cap_mib=512.0
        )
        self.assertTrue(report.all_passed, msg=[(c.name, c.detail) for c in report.checks if not c.passed])
        names = {check.name for check in report.checks}
        self.assertIn("acid_tank_quarantine_keeps_formal_weights_clean", names)
        self.assertIn("rollback_reconciliation_is_equivalent_and_fence_consistent", names)
        self.assertIn(
            "partitioned_batch_settlement_equals_direct_under_constant_conditions", names
        )
        perf = next(
            check
            for check in report.checks
            if check.name.startswith("full_load")
        )
        self.assertLessEqual(perf.evidence["pipeline_p95_batch_latency_ms"], 2000.0)
        self.assertLessEqual(perf.evidence["process_rss_peak_mib"], 512.0)

    def test_cli_adjudicate_command_returns_zero_and_json_verdict(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "adjudicate",
                    "--seed",
                    "1517",
                    "--items",
                    "120",
                    "--batches",
                    "4",
                    "--latency-cap-ms",
                    "2000",
                    "--memory-cap-mib",
                    "512",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])
        self.assertEqual(payload["verdict"], "RULED_PASS")
        self.assertEqual(payload["total_count"], 6)


if __name__ == "__main__":
    unittest.main()
