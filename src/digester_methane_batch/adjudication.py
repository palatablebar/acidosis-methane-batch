"""Systematic adjudication and evidence harness for the acidosis overload incident.

The incident statement requires a single ruling across four coupled guarantees,
all exercised through the shipped public surface (the ``commit`` channel, the
WAL ledger/rollback path, the parity kit, and the benchmark):

1. An acidifying tank flagged by the drift gate must never distort the formal
   methanogenesis weights through the existing submission channel.
2. Rollback reconciliation must stay equivalent, including re-committing after
   a rollback (generation/epoch fencing must remain aligned).
3. Under constant operating conditions, partitioned batch settlement must be
   bit-exact equivalent to direct single-shot settlement — including large
   tank-temperature offsets and constant C/N columns.
4. Full-load tank-distinguished batch settlement must stay within explicit
   P95 latency and peak-memory caps.

The module also codifies the tiered operational policy that resolves the
``healthy-only jitter`` versus ``whole-zone shutdown`` dilemma:
``nominal -> quarantined_continue -> thin_sample_hold -> all_quarantined_hold``.
"""

from __future__ import annotations

import json
import math
import os
import resource
import tempfile
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable

from .http_api import DigesterHttpDispatcher
from .methane_parity_kit import MethaneParityKitService, build_synthetic_digester_feed
from .pipeline import DigesterMethanePipeline, DigesterPipelineConfig
from .biogas_yield_norm import BiogasYieldNormService
from .methanogen_step import MethanogenStepService
from .slurry_feed_slice import SlurryFeedRecord

ADJUDICATION_TITLE = "消化罐酸化过载 · 正式模型防污染与分批等价系统裁定"

# Explicit operational ceilings enforced by the evidence run. The implementation
# has wide margin on the reference hardware; the caps turn the narrative
# constraints into machine-checked gates rather than prose.
DEFAULT_LATENCY_CAP_MS = 500.0
DEFAULT_MEMORY_CAP_MIB = 256.0
DEFAULT_SEED = 1517
DEFAULT_ITEMS = 2400
DEFAULT_BATCHES = 12

ADJUDICATION_RULING: dict[str, Any] = {
    "incident": "feed_overload_acidosis_causes_biogas_collapse",
    "primary_decision": "QUARANTINE_ACID_TANKS_CONTINUE_HEALTHY_SETTLEMENT",
    "channel": "POST /api/v1/digesters/commit (DigesterMethanePipeline.commit_batch)",
    "planes": {
        "audit_monitoring_plane": "all valid records -> global calibration -> envelope -> drift gate",
        "formal_model_plane": "gate-clean healthy records -> calibration -> gradients -> clipped decay step -> weights",
    },
    "policy_tiers": [
        {"mode": "nominal", "action": "全量罐区正常结算", "formal_update": True},
        {
            "mode": "quarantined_continue",
            "condition": "gate flags >=1 acid/robust-outlier tank and healthy records >= min_formal_samples",
            "action": "隔离酸化罐，仅以健康罐续算正式权重；罐区不停机、调度不中断",
            "formal_update": True,
        },
        {
            "mode": "thin_sample_hold",
            "condition": "healthy record count < min_formal_samples",
            "action": "冻结正式权重抑制小样本抖动，监测/漂移基线/告警继续",
            "formal_update": False,
        },
        {
            "mode": "all_quarantined_hold",
            "condition": "every tank is quarantined",
            "action": "正式模型冻结于上一稳定代，调度继续使用末次稳定权重并升级告警（不做整区扣停）",
            "formal_update": False,
        },
    ],
    "invariants": [
        "acid_quarantine_does_not_enter_formal_weights",
        "rollback_then_recommit_is_fence_consistent_and_numeric_equivalent",
        "partitioned_batch_settlement_equals_direct_for_constant_regime",
        "full_load_p95_latency_and_peak_memory_within_caps",
    ],
}


@dataclass(frozen=True)
class AdjudicationCheck:
    """One adjudicated guarantee with its pass state and reproducible evidence."""

    name: str
    passed: bool
    ruling: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "ruling": self.ruling,
            "detail": self.detail,
            "evidence": _json_safe(self.evidence),
        }


@dataclass(frozen=True)
class AdjudicationReport:
    """Aggregate adjudication verdict and every evidence check."""

    title: str
    seed: int
    generated_at_s: float
    caps: dict[str, float]
    ruling: dict[str, Any]
    checks: tuple[AdjudicationCheck, ...]
    metrics: dict[str, Any]

    @property
    def all_passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def verdict(self) -> str:
        return "RULED_PASS" if self.all_passed else "RULED_FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "verdict": self.verdict,
            "all_passed": self.all_passed,
            "seed": self.seed,
            "generated_at_s": self.generated_at_s,
            "caps": self.caps,
            "ruling": self.ruling,
            "metrics": _json_safe(self.metrics),
            "checks": [check.to_dict() for check in self.checks],
            "passed_count": sum(1 for check in self.checks if check.passed),
            "total_count": len(self.checks),
        }


def _json_safe(value: Any) -> Any:
    """Recursively convert Decimal/tuple/dataclass-ish values to JSON-safe data."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _direct_weights_digest(records: list[Any] | tuple[Any, ...]) -> str:
    """Canonical single-shot service settlement used as the direct-computation oracle."""
    norm_out = BiogasYieldNormService().fit_and_transform(
        list(records), generation=1, epoch=1
    )
    step_svc = MethanogenStepService()
    step_svc.stage_micro_batch(norm_out.records, generation=0, epoch=1)
    receipt = step_svc.commit_staged_step(
        expected_generation=0, target_generation=1, epoch=1
    )
    return receipt.weights.weights_digest


def _run_check(name: str, ruling: str, fn: Callable[[], tuple[str, dict[str, Any]]]) -> AdjudicationCheck:
    try:
        detail, evidence = fn()
        return AdjudicationCheck(name=name, passed=True, ruling=ruling, detail=detail, evidence=evidence)
    except AssertionError as exc:
        return AdjudicationCheck(
            name=name, passed=False, ruling=ruling,
            detail=f"invariant assertion failed: {exc}", evidence={},
        )
    except Exception as exc:  # noqa: BLE001 - adjudication must record every failure mode
        return AdjudicationCheck(
            name=name, passed=False, ruling=ruling,
            detail=f"{type(exc).__name__}: {exc}", evidence={},
        )


def _check_acid_routing(seed: int) -> AdjudicationCheck:
    def run() -> tuple[str, dict[str, Any]]:
        acid_addr = "bay-west/tank-02"
        feed = build_synthetic_digester_feed(36, seed=seed, acid_tank=acid_addr)
        acid_rows = [row for row in feed if row.tank_address == acid_addr]

        pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            routed = pipeline.commit_batch(
                batch_key="adjudicate-acid-routed", raw_records=feed, expected_generation=0
            )
        finally:
            pipeline.close()
        routing = routed["settlement_routing"]
        assert routing["mode"] == "quarantined_continue", routing
        assert acid_addr in routing["quarantined_tanks"], routing["quarantined_tanks"]
        assert routing["excluded_record_count"] == len(acid_rows)
        assert routed["drift_gate"]["status"] == "quarantined"

        # Precise same-batch oracle: formal weights must equal a direct settlement
        # over exactly the records the gate did not quarantine.
        quarantined = set(routing["quarantined_tanks"])
        formal_rows = [row for row in feed if row.tank_address not in quarantined]
        direct_filtered = _direct_weights_digest(formal_rows)
        assert routed["step"]["weights"]["weights_digest"] == direct_filtered, (
            routed["step"]["weights"]["weights_digest"],
            direct_filtered,
        )

        # Existing HTTP submission channel carries the same ruling.
        http_pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            dispatcher = DigesterHttpDispatcher(http_pipeline)
            body = json.dumps(
                {
                    "batch_key": "adjudicate-http-acid",
                    "records": [row.to_dict() for row in feed],
                    "expected_generation": 0,
                }
            ).encode("utf-8")
            code, payload = dispatcher.dispatch("POST", "/api/v1/digesters/commit", body)
            assert code == 200, (code, payload)
            http_routing = payload["settlement_routing"]
            assert acid_addr in http_routing["quarantined_tanks"]
            assert payload["step"]["weights"]["weights_digest"] == direct_filtered
            health_code, health = dispatcher.dispatch("GET", "/healthz", b"")
            assert health_code == 200 and health["status"] == "ok"
        finally:
            http_pipeline.close()

        # Channel-pattern oracle: a fresh pipeline committing only the known
        # healthy subset under an isolated hard-threshold gate must match the
        # routed full-feed commit for any seed (robust relative-outlier rule is
        # disabled by raising z; the hard VFA threshold still fires on the acid).
        isolated_cfg = DigesterPipelineConfig(db_path=":memory:", robust_outlier_z=10_000.0)
        iso_routed_p = DigesterMethanePipeline(isolated_cfg)
        iso_healthy_p = DigesterMethanePipeline(isolated_cfg)
        try:
            iso_routed = iso_routed_p.commit_batch(
                batch_key="adjudicate-isolated-all", raw_records=feed, expected_generation=0
            )
            healthy_only = [row for row in feed if row.tank_address != acid_addr]
            iso_healthy = iso_healthy_p.commit_batch(
                batch_key="adjudicate-isolated-healthy",
                raw_records=healthy_only,
                expected_generation=0,
            )
            assert iso_routed["settlement_routing"]["quarantined_tanks"] == [acid_addr]
            assert iso_healthy["settlement_routing"]["quarantined_tanks"] == []
            assert (
                iso_routed["step"]["weights"]["weights_digest"]
                == iso_healthy["step"]["weights"]["weights_digest"]
            )
        finally:
            iso_routed_p.close()
            iso_healthy_p.close()

        # Negative control: with routing switched off the acid rows DO bias the
        # formal weights and the digest equals the contaminated direct oracle.
        naive_p = DigesterMethanePipeline(
            DigesterPipelineConfig(db_path=":memory:", acid_quarantine_routing=False)
        )
        try:
            naive = naive_p.commit_batch(
                batch_key="adjudicate-acid-naive", raw_records=feed, expected_generation=0
            )
            assert naive["settlement_routing"]["mode"] == "routing_disabled"
        finally:
            naive_p.close()
        direct_all = _direct_weights_digest(feed)
        assert naive["step"]["weights"]["weights_digest"] == direct_all
        assert naive["step"]["weights"]["weights_digest"] != routed["step"]["weights"]["weights_digest"]

        evidence = {
            "seed": seed,
            "feed_records": len(feed),
            "acid_tank": acid_addr,
            "acid_records": len(acid_rows),
            "default_routing": routing,
            "routed_weights_digest": routed["step"]["weights"]["weights_digest"],
            "direct_filtered_weights_digest": direct_filtered,
            "naive_contaminated_weights_digest": naive["step"]["weights"]["weights_digest"],
            "http_status": 200,
            "channel_pattern_cross_pipeline_equal": True,
        }
        detail = (
            f"酸化罐 {acid_addr} 的 {len(acid_rows)} 条记录被隔离；正式权重摘要与"
            f"去酸化直算一致（{routed['step']['weights']['weights_digest'][:16]}…），"
            f"HTTP 提交通道同构；关闭路由的对照运行复现污染摘要。"
        )
        return detail, evidence

    return _run_check(
        "acid_tank_quarantine_keeps_formal_weights_clean",
        "QUARANTINE_ACID_TANKS_CONTINUE_HEALTHY_SETTLEMENT",
        run,
    )


def _make_policy_records(
    *,
    healthy_tanks: dict[str, int],
    acid_tanks: dict[str, int],
    seed: int = 31,
) -> list[Any]:
    """Build explicit tank-count controlled telemetry for policy-tier tests."""
    import random

    rng = random.Random(seed)
    rows: list[Any] = []
    seq = 1
    for addr, count in {**healthy_tanks, **acid_tanks}.items():
        bay, tank = addr.split("/")
        is_acid = addr in acid_tanks
        for _ in range(count):
            vfa = round(0.78 + rng.uniform(0.0, 0.08), 4) if is_acid else round(0.21 + rng.uniform(-0.03, 0.05), 4)
            yld = round(0.24 + rng.uniform(-0.01, 0.01), 6) if is_acid else round(0.34 + rng.uniform(-0.01, 0.01), 6)
            rows.append(
                SlurryFeedRecord(
                    digester_bay=bay,
                    tank_id=tank,
                    feed_seq=seq,
                    event_ts_s=1_700_000_000.0 + seq * 60.0,
                    volatile_solids_pct=round(9.0 + rng.uniform(-1, 2), 4),
                    cn_ratio=round(20.0 + rng.uniform(-2, 2), 4),
                    tank_temp_c=round(38.0 + rng.uniform(-0.8, 0.8), 4),
                    vfa_alk_ratio=vfa,
                    methane_yield_m3_per_kg_vs=yld,
                )
            )
            seq += 1
    return rows


def _check_sample_sufficiency_policy() -> AdjudicationCheck:
    def run() -> tuple[str, dict[str, Any]]:
        # Six healthy rows across three tanks vs one heavily acidified tank.
        feed = _make_policy_records(
            healthy_tanks={
                "bay-east/tank-01": 2,
                "bay-east/tank-02": 2,
                "bay-west/tank-01": 2,
            },
            acid_tanks={"bay-west/tank-02": 8},
        )
        baseline_p = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            genesis_digest = baseline_p.query_state()["weights"]["weights_digest"]
        finally:
            baseline_p.close()

        thin_p = DigesterMethanePipeline(
            DigesterPipelineConfig(db_path=":memory:", min_formal_samples=100)
        )
        try:
            before = thin_p.query_state()["weights"]["weights_digest"]
            thin = thin_p.commit_batch(
                batch_key="policy-thin-hold", raw_records=feed, expected_generation=0
            )
            after = thin_p.query_state()["weights"]["weights_digest"]
        finally:
            thin_p.close()
        assert before == genesis_digest
        assert thin["settlement_routing"]["mode"] == "thin_sample_hold", thin["settlement_routing"]
        assert thin["step"]["sample_count"] == 0
        assert after == genesis_digest, (before, after, genesis_digest)
        assert "bay-west/tank-02" in thin["drift_gate"]["quarantined_tanks"]

        # Default threshold (1): the same healthy support is enough -> continue and
        # the formal weights equal the direct settlement on healthy rows only.
        cont_p = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            cont = cont_p.commit_batch(
                batch_key="policy-continue", raw_records=feed, expected_generation=0
            )
            health_code, health = DigesterHttpDispatcher(cont_p).dispatch("GET", "/healthz", b"")
            assert health_code == 200 and health["head_generation"] == 1
        finally:
            cont_p.close()
        healthy_rows = [
            row for row in feed if row.tank_address != "bay-west/tank-02"
        ]
        assert cont["settlement_routing"]["mode"] == "quarantined_continue"
        assert cont["step"]["weights"]["weights_digest"] == _direct_weights_digest(healthy_rows)

        # Every tank acidified -> all_quarantined_hold: freeze, keep serving.
        all_acid = _make_policy_records(
            healthy_tanks={},
            acid_tanks={"bay-east/tank-01": 4, "bay-west/tank-01": 4},
        )
        all_p = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            all_genesis = all_p.query_state()["weights"]["weights_digest"]
            allq = all_p.commit_batch(
                batch_key="policy-all-hold", raw_records=all_acid, expected_generation=0
            )
            state = all_p.query_state()
            code, health = DigesterHttpDispatcher(all_p).dispatch("GET", "/healthz", b"")
        finally:
            all_p.close()
        assert allq["settlement_routing"]["mode"] == "all_quarantined_hold", allq["settlement_routing"]
        assert allq["step"]["sample_count"] == 0
        assert state["weights"]["weights_digest"] == all_genesis
        assert code == 200 and health["status"] == "ok" and health["head_generation"] == 1
        assert set(allq["drift_gate"]["quarantined_tanks"]) == {
            "bay-east/tank-01",
            "bay-west/tank-01",
        }

        evidence = {
            "thin_hold_mode": thin["settlement_routing"]["mode"],
            "thin_weights_frozen": after == before,
            "continue_mode": cont["settlement_routing"]["mode"],
            "continue_matches_healthy_direct": True,
            "all_quarantined_mode": allq["settlement_routing"]["mode"],
            "service_still_healthy_during_hold": True,
        }
        detail = (
            "分级裁定生效：健康样本不足时冻结权重防抖动（摘要不变）；样本充足时"
            "隔离酸化罐并以健康罐直算等价续算；全罐酸化时冻结于上一稳定代且"
            "/healthz 与调度状态仍可用，避免整区扣停。"
        )
        return detail, evidence

    return _run_check(
        "tiered_sample_sufficiency_policy_avoids_jitter_and_zone_shutdown",
        "TIERED_ROUTING_CONTINUE_OR_FREEZE_NEVER_SHUT_DOWN_ZONE",
        run,
    )


def _check_batch_direct_equivalence(seed: int) -> AdjudicationCheck:
    def run() -> tuple[str, dict[str, Any]]:
        kit = MethaneParityKitService(shard_count=4)
        const_cn = [
            type(row)(**{**row.to_dict(), "cn_ratio": 22.0})
            for row in build_synthetic_digester_feed(24, seed=seed)
        ]
        regimes = {
            "constant_regime": build_synthetic_digester_feed(24, seed=seed),
            "large_temperature_offset_1e6": build_synthetic_digester_feed(
                24, seed=seed, temp_offset_c=1_000_000.0
            ),
            "constant_cn_ratio": const_cn,
        }
        regime_evidence: dict[str, Any] = {}
        for label, feed in regimes.items():
            report = kit.verify_batch_settlement_equivalence(
                feed, partitions=4, scenario=label, seed=seed
            )
            assert report.all_equal, report.to_dict()
            regime_evidence[label] = {
                "record_count": report.record_count,
                "partitions": report.partitions,
                "feature_checksum_equal": report.direct_feature_checksum
                == report.partitioned_feature_checksum,
                "reduction_digest_equal": report.direct_reduction_digest
                == report.partitioned_reduction_digest,
                "weights_digest_equal": report.direct_weights_digest
                == report.partitioned_weights_digest,
                "prediction_checksum_equal": report.direct_prediction_checksum
                == report.partitioned_prediction_checksum,
            }

        # Root-cause evidence: independent per-batch refits (the old cross-commit
        # behavior) anchor different medians/scales under offset/low variance.
        offset_feed = regimes["large_temperature_offset_1e6"]
        naive_calibrations = []
        norm_svc = BiogasYieldNormService()
        for part in (offset_feed[:12], offset_feed[12:]):
            out = norm_svc.fit_and_transform(part, generation=1, epoch=1, commit_state=False)
            cal = out.calibration.to_dict()
            naive_calibrations.append(
                {"medians": cal["medians"], "scales": cal["scales"], "constant_mask": cal["constant_mask"]}
            )
        global_cal = BiogasYieldNormService().fit_calibration(
            offset_feed, generation=1, epoch=1
        ).to_dict()
        naive_diverges = any(
            part_cal["scales"] != global_cal["scales"] or part_cal["medians"] != global_cal["medians"]
            for part_cal in naive_calibrations
        )
        assert naive_diverges  # documents the diagnosed failure mode, now bypassed

        # Operational channel: settle the same window as two tank/zone batches via
        # settle_batch_window vs one direct commit on the union.
        feed = regimes["constant_regime"]
        window_p = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        direct_p = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            window = window_p.settle_batch_window(
                window_key="adjudicate-window",
                batches=[feed[:12], feed[12:]],
                expected_generation=0,
            )
            direct = direct_p.commit_batch(
                batch_key="adjudicate-direct-union", raw_records=feed, expected_generation=0
            )
            assert window["window_partition_count"] == 2
            assert len(window["window_accounts"]) == 2
            assert window["step"]["weights"]["weights_digest"] == direct["step"]["weights"]["weights_digest"]
            assert window["normalization"]["feature_checksum"] == direct["normalization"]["feature_checksum"]
            assert window["formal_reduction_digest"] == direct["formal_reduction_digest"]
        finally:
            window_p.close()
            direct_p.close()

        evidence = {
            "regimes": regime_evidence,
            "naive_independent_batch_calibrations_diverge": naive_diverges,
            "naive_offset_half_calibrations": naive_calibrations,
            "global_offset_calibration": {
                "medians": global_cal["medians"],
                "scales": global_cal["scales"],
            },
            "pipeline_window_vs_direct": "all digests equal",
        }
        detail = (
            "恒定工况、+1e6 罐温大偏移、碳氮比恒定三种情形下，四分区规范分批结算的"
            "feature/reduction/weights/prediction 摘要均与直算逐位一致；窗口通道与单次"
            "直提交通道权重摘要一致；旧的逐批独立拟合校准确实彼此漂移（根因留证）。"
        )
        return detail, evidence

    return _run_check(
        "partitioned_batch_settlement_equals_direct_under_constant_conditions",
        "BATCH_SETTLEMENT_BIT_EXACT_EQUIVALENCE_TO_DIRECT",
        run,
    )


def _check_rollback_reconciliation(seed: int) -> AdjudicationCheck:
    def run() -> tuple[str, dict[str, Any]]:
        feed = build_synthetic_digester_feed(24, seed=seed, acid_tank="bay-west/tank-02")
        with tempfile.TemporaryDirectory(prefix="digester-adjudicate-") as tmpdir:
            db_path = os.path.join(tmpdir, "digester_ledger.db")
            pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=db_path))
            try:
                b1 = pipeline.commit_batch(
                    batch_key="rb-b1", raw_records=feed[:12], expected_generation=0
                )
                w1 = b1["step"]["weights"]["weights_digest"]
                b2 = pipeline.commit_batch(
                    batch_key="rb-b2", raw_records=feed[12:], expected_generation=1
                )
                w2 = b2["step"]["weights"]["weights_digest"]
                rollback = pipeline.rollback_version(1)
                assert rollback["new_epoch"] == 2
                assert rollback["rolled_back_generations"] == [2]
                state = pipeline.query_state()
                assert state["head_generation"] == 1
                assert state["active_epoch"] == 2
                assert state["weights"]["weights_digest"] == w1
                assert state["drift_gate"]["epoch"] == 2

                # The planted reconciliation defect: post-rollback commit used to
                # raise GenerationFenceError because ledger gen MAX+1 != head+1.
                reconciled = pipeline.commit_batch(
                    batch_key="rb-b2-reconciled",
                    raw_records=feed[12:],
                    expected_generation=1,
                )
                head_after = pipeline.query_state()["head_generation"]
                assert reconciled["commit"]["generation"] == head_after
                assert reconciled["step"]["generation"] == reconciled["commit"]["generation"]
                w_reconciled = reconciled["step"]["weights"]["weights_digest"]
            finally:
                pipeline.close()

            # Reopen the WAL file from a fresh process-like instance: hydration must
            # restore head/epoch/weights and the channel must keep accepting commits.
            reopened = DigesterMethanePipeline(DigesterPipelineConfig(db_path=db_path))
            try:
                reopened_state = reopened.query_state()
                head_snapshot = reopened._ledger.get_active_head()  # noqa: SLF001
                assert reopened_state["head_generation"] == head_snapshot.generation
                assert (
                    reopened_state["weights"]["weights_digest"]
                    == head_snapshot.weights_state["weights_digest"]
                )
                follow_up = reopened.commit_batch(
                    batch_key="rb-b3-after-reopen",
                    raw_records=feed[:6],
                    expected_generation=reopened_state["head_generation"],
                )
                assert (
                    follow_up["commit"]["generation"]
                    == reopened.query_state()["head_generation"]
                )
                journal = reopened._ledger.journal_mode()  # noqa: SLF001
            finally:
                reopened.close()

        # Numeric reconciliation oracle: the rollback->recommit trajectory must
        # reproduce the no-rollback b1->b2 trajectory (same restored step index,
        # same decay LR, same routed records).
        ref = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        try:
            ref_b1 = ref.commit_batch(
                batch_key="ref-b1", raw_records=feed[:12], expected_generation=0
            )
            ref_b2 = ref.commit_batch(
                batch_key="ref-b2", raw_records=feed[12:], expected_generation=1
            )
        finally:
            ref.close()
        assert ref_b1["step"]["weights"]["weights_digest"] == w1
        assert ref_b2["step"]["weights"]["weights_digest"] == w_reconciled

        evidence = {
            "w1_generation1_digest": w1,
            "w2_original_generation2_digest": w2,
            "rollback_new_epoch": 2,
            "rolled_back_generations": [2],
            "post_rollback_commit_generation": reconciled["commit"]["generation"],
            "post_rollback_step_generation": reconciled["step"]["generation"],
            "reopened_journal_mode": journal,
            "rollback_recommit_matches_no_rollback_trajectory": True,
        }
        detail = (
            "回滚到 gen1 后 epoch 递增、权重/校准/漂移基线等价恢复；回滚后重提"
            "不再触发代际栅栏错误，台账代际与模块标签一致；WAL 文件重开水合一致，"
            "且回滚-重算轨迹与无回滚顺序结算的权重摘要逐位相同。"
        )
        return detail, evidence

    return _run_check(
        "rollback_reconciliation_is_equivalent_and_fence_consistent",
        "ROLLBACK_RECONCILIATION_EQUIVALENT",
        run,
    )


def _check_parity_and_fault_replay() -> AdjudicationCheck:
    def run() -> tuple[str, dict[str, Any]]:
        kit = MethaneParityKitService(shard_count=4)
        parity = kit.verify_six_mode_parity(seed=1517)
        assert parity.all_equal, list(parity.mismatches)
        fault = kit.run_fault_replay()
        assert fault.all_passed, [
            f"{c.name}: {c.detail}" for c in fault.checks if not c.passed
        ]
        evidence = {
            "six_mode_parity": parity.to_dict(),
            "fault_replay": fault.to_dict(),
        }
        passed_count = sum(1 for check in fault.checks if check.passed)
        detail = (
            f"六模式 parity 全部一致（mismatches={list(parity.mismatches)}）；"
            f"故障重放 {passed_count}/{len(fault.checks)} 项全部通过。"
        )
        return detail, evidence

    return _run_check(
        "six_mode_parity_and_fault_replay_remain_green",
        "EXISTING_INVARIANT_SUITE_GREEN",
        run,
    )


def _check_full_load_caps(
    items: int, batches: int, latency_cap_ms: float, memory_cap_mib: float
) -> AdjudicationCheck:
    def run() -> tuple[str, dict[str, Any]]:
        kit = MethaneParityKitService(shard_count=4)
        feed = build_synthetic_digester_feed(items, seed=20261212)
        chunk_size = max(1, (items + batches - 1) // batches)

        tracemalloc.start()
        started = time.perf_counter()
        pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:", shard_count=4))
        latencies_ms: list[float] = []
        try:
            for batch_index, start in enumerate(range(0, len(feed), chunk_size)):
                part = feed[start : start + chunk_size]
                batch_started = time.perf_counter()
                receipt = pipeline.commit_batch(
                    batch_key=f"full-load-settlement-{batch_index}",
                    raw_records=part,
                    expected_generation=batch_index,
                )
                latencies_ms.append((time.perf_counter() - batch_started) * 1000.0)
                assert receipt["commit"]["generation"] == batch_index + 1
        finally:
            pipeline.close()
        total_ms = (time.perf_counter() - started) * 1000.0
        _, peak_traced_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latencies_ms.sort()
        p95_index = min(
            len(latencies_ms) - 1,
            max(0, math.ceil(0.95 * len(latencies_ms)) - 1),
        )
        p95_ms = latencies_ms[p95_index]
        peak_trace_mib = peak_traced_bytes / (1024.0 * 1024.0)
        rss_peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        bench = kit.run_benchmark(items=items, batches=batches)

        assert p95_ms <= latency_cap_ms, {
            "p95_ms": p95_ms,
            "cap_ms": latency_cap_ms,
        }
        assert rss_peak_mib <= memory_cap_mib, {
            "rss_peak_mib": rss_peak_mib,
            "cap_mib": memory_cap_mib,
        }
        assert peak_trace_mib <= memory_cap_mib

        evidence = {
            "items": items,
            "batches": len(latencies_ms),
            "chunk_size": chunk_size,
            "pipeline_total_elapsed_ms": round(total_ms, 3),
            "pipeline_p95_batch_latency_ms": round(p95_ms, 4),
            "latency_cap_ms": latency_cap_ms,
            "latency_margin_ratio": round(latency_cap_ms / max(p95_ms, 1e-9), 2),
            "tracemalloc_peak_mib": round(peak_trace_mib, 3),
            "process_rss_peak_mib": round(rss_peak_mib, 2),
            "memory_cap_mib": memory_cap_mib,
            "memory_margin_ratio": round(memory_cap_mib / max(rss_peak_mib, 1e-9), 2),
            "kit_benchmark": bench.to_dict(),
        }
        detail = (
            f"满载 {items} 条 / {len(latencies_ms)} 个罐区分批：P95 单批延迟 "
            f"{p95_ms:.2f}ms（上限 {latency_cap_ms:.0f}ms），进程峰值 RSS "
            f"{rss_peak_mib:.1f}MiB / tracemalloc {peak_trace_mib:.2f}MiB"
            f"（上限 {memory_cap_mib:.0f}MiB），均未突破。"
        )
        return detail, evidence

    return _run_check(
        "full_load_batch_settlement_respects_latency_and_memory_caps",
        "PERFORMANCE_AND_MEMORY_CAPS_NOT_BREACHED",
        run,
    )


def run_adjudication(
    *,
    seed: int = DEFAULT_SEED,
    items: int = DEFAULT_ITEMS,
    batches: int = DEFAULT_BATCHES,
    latency_cap_ms: float = DEFAULT_LATENCY_CAP_MS,
    memory_cap_mib: float = DEFAULT_MEMORY_CAP_MIB,
) -> AdjudicationReport:
    """Execute the complete systematic ruling and return an evidence report."""
    if items < 1 or batches < 1:
        raise ValueError("items and batches must be >= 1")
    if latency_cap_ms <= 0 or memory_cap_mib <= 0:
        raise ValueError("caps must be positive")

    checks = (
        _check_acid_routing(seed),
        _check_sample_sufficiency_policy(),
        _check_batch_direct_equivalence(seed),
        _check_rollback_reconciliation(seed),
        _check_parity_and_fault_replay(),
        _check_full_load_caps(items, batches, latency_cap_ms, memory_cap_mib),
    )
    metrics: dict[str, Any] = {
        "checks_passed": sum(1 for check in checks if check.passed),
        "checks_total": len(checks),
    }
    return AdjudicationReport(
        title=ADJUDICATION_TITLE,
        seed=seed,
        generated_at_s=time.time(),
        caps={
            "p95_batch_latency_ms": latency_cap_ms,
            "peak_memory_mib": memory_cap_mib,
        },
        ruling=ADJUDICATION_RULING,
        checks=checks,
        metrics=metrics,
    )


def render_markdown(report: AdjudicationReport) -> str:
    """Render the adjudication report as a human-readable Chinese evidence memo."""
    data = report.to_dict()
    lines: list[str] = []
    lines.append(f"# {report.title}")
    lines.append("")
    lines.append(f"- 裁定结论：**{report.verdict}**（{data['passed_count']}/{data['total_count']} 项依据通过）")
    lines.append(f"- 确定性种子：`{report.seed}`")
    lines.append(
        f"- 上限：P95 单批延迟 ≤ {report.caps['p95_batch_latency_ms']:.0f} ms；"
        f"峰值内存 ≤ {report.caps['peak_memory_mib']:.0f} MiB"
    )
    lines.append("")
    lines.append("## 裁定策略（分级路由，不停整区）")
    lines.append("")
    for tier in ADJUDICATION_RULING["policy_tiers"]:
        lines.append(
            f"- **{tier['mode']}**：{tier['condition'] if 'condition' in tier else '无隔离'} → {tier['action']}"
        )
    lines.append("")
    lines.append("## 逐项依据")
    lines.append("")
    for check in report.checks:
        mark = "✅" if check.passed else "❌"
        lines.append(f"### {mark} {check.name}")
        lines.append(f"- 裁定：`{check.ruling}`")
        lines.append(f"- 证据：{check.detail}")
        if check.evidence:
            lines.append("- 关键数据：")
            for key, value in check.evidence.items():
                rendered = json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True)
                if len(rendered) > 600:
                    rendered = rendered[:600] + " …"
                lines.append(f"  - `{key}`: `{rendered}`")
        lines.append("")
    lines.append("## 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v")
    lines.append("PYTHONPATH=src python3 -m digester_methane_batch fault-replay")
    lines.append(
        "PYTHONPATH=src python3 -m digester_methane_batch adjudicate "
        f"--seed {report.seed} --items {items_cli(report)} --batches {batches_cli(report)}"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def items_cli(report: AdjudicationReport) -> int:
    perf = next((c.evidence for c in report.checks if c.name == "full_load_batch_settlement_respects_latency_and_memory_caps"), {})
    return int(perf.get("items", DEFAULT_ITEMS))


def batches_cli(report: AdjudicationReport) -> int:
    perf = next((c.evidence for c in report.checks if c.name == "full_load_batch_settlement_respects_latency_and_memory_caps"), {})
    return int(perf.get("batches", DEFAULT_BATCHES))
