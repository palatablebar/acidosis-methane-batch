"""Six-mode parity verification, fault-replay harness, and linear memory benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from digester_methane_batch.acidosis_drift_gate import AcidosisDriftGateService, AcidosisFenceError, compute_max_shifted_weights
from digester_methane_batch.biogas_yield_norm import BiogasYieldNormService
from digester_methane_batch.digester_ckpt_db import BatchKeyConflictError, DigesterCkptDbService, OptimisticConflictError
from digester_methane_batch.methanogen_step import GenerationFenceError, MethanogenStepService
from digester_methane_batch.slurry_feed_slice import SlurryFeedRecord, SlurryFeedSliceService, SlurrySlicePolicy
from digester_methane_batch.tank_shard_reduce import TankShardReduceService

from .contracts import (
    BatchSettlementParityReport,
    BenchmarkReport,
    FaultReplayCheck,
    FaultReplayReport,
    ModeParityOutcome,
    SixModeParityReport,
)


def build_synthetic_digester_feed(
    count: int = 24, *, seed: int = 1517, base_ts_s: float = 1_700_000_000.0,
    temp_offset_c: float = 0.0, acid_tank: str | None = None,
) -> tuple[SlurryFeedRecord, ...]:
    """Generate deterministic food-waste anaerobic digester slurry telemetry records."""
    rng = random.Random(seed)
    bays, tanks = ("bay-east", "bay-west"), ("tank-01", "tank-02", "tank-03")
    records: list[SlurryFeedRecord] = []
    for idx in range(count):
        bay, tank = bays[idx % 2], tanks[(idx // 2) % 3]
        vs_pct = round(8.5 + rng.uniform(-1.8, 3.2), 4)
        cn = round(20.0 + rng.uniform(-3.5, 4.5), 4)
        temp_c = round(37.8 + rng.uniform(-1.4, 1.6) + temp_offset_c, 4)
        vfa = round(0.72 + rng.uniform(0.02, 0.14), 4) if acid_tank == f"{bay}/{tank}" else round(0.22 + rng.uniform(-0.06, 0.09), 4)
        raw_yield = 0.34 + 0.012 * (vs_pct - 9.0) + 0.005 * (cn - 20.0) - 0.14 * max(0.0, vfa - 0.25) + rng.uniform(-0.015, 0.015)
        records.append(
            SlurryFeedRecord(
                digester_bay=bay, tank_id=tank, feed_seq=idx + 1, event_ts_s=base_ts_s + float(idx * 60),
                volatile_solids_pct=vs_pct, cn_ratio=cn, tank_temp_c=temp_c, vfa_alk_ratio=vfa,
                methane_yield_m3_per_kg_vs=round(max(0.05, raw_yield), 6), batch_tag=f"feed-{seed}",
            )
        )
    return tuple(records)


def _hash_dict(data: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


class MethaneParityKitService:
    """Runs six-mode invariance verification, fault replays, and O(N) memory benchmarks."""

    def __init__(self, shard_count: int = 4) -> None:
        self._shard_count = shard_count

    def _execute_mode(self, mode: str, records: Sequence[SlurryFeedRecord], policy: SlurrySlicePolicy) -> ModeParityOutcome:
        slicer = SlurryFeedSliceService(policy)
        norm_svc = BiogasYieldNormService()
        reducer = TankShardReduceService()
        step_svc = MethanogenStepService()

        bundle = slicer.slice_records(records, policy=policy)
        norm_out = norm_svc.fit_and_transform(bundle.valid_records, generation=1, epoch=1)
        if mode == "single":
            chunks = tuple((rec,) for rec in norm_out.records)
            envelope = reducer.reduce_sharded_batches(chunks)
            for chunk in chunks:
                step_svc.stage_micro_batch(chunk, generation=0, epoch=1)
        elif mode == "micro":
            chunks = tuple(norm_out.records[i : i + 3] for i in range(0, len(norm_out.records), 3))
            envelope = reducer.reduce_sharded_batches(chunks)
            for chunk in chunks:
                step_svc.stage_micro_batch(chunk, generation=0, epoch=1)
        elif mode == "sharded":
            by_key = {rec.key: rec for rec in norm_out.records}
            sharded_norm = {sid: tuple(by_key[r.canonical_key] for r in rows) for sid, rows in bundle.shards.items()}
            envelope = reducer.reduce_sharded_batches(sharded_norm)
            for sid in sorted(sharded_norm):
                step_svc.stage_micro_batch(sharded_norm[sid], generation=0, epoch=1)
        else:
            envelope = reducer.reduce_records(norm_out.records)
            step_svc.stage_micro_batch(norm_out.records, generation=0, epoch=1)

        receipt = step_svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
        return ModeParityOutcome(
            mode=mode,
            valid_count=envelope.record_count,
            feature_checksum=norm_out.feature_checksum,
            reduction_digest=envelope.reduction_digest,
            weights_digest=receipt.weights.weights_digest,
            prediction_checksum=_hash_dict(step_svc.predict_batch(norm_out.records)),
        )

    def verify_six_mode_parity(self, records: Sequence[SlurryFeedRecord] | None = None, *, seed: int = 1517) -> SixModeParityReport:
        """Verify bit-exact parity across single, micro, full, shuffled, sharded, and padded modes."""
        base = tuple(records) if records is not None else build_synthetic_digester_feed(24, seed=seed)
        cutoff = max((r.event_ts_s for r in base), default=1_700_000_000.0)
        policy = SlurrySlicePolicy(causal_cutoff_ts_s=cutoff, shard_count=self._shard_count)

        rng = random.Random(seed + 99)
        shuffled = list(base)
        rng.shuffle(shuffled)
        padded = list(base) + [
            SlurryFeedRecord("bay-east", "tank-pad", 9991, cutoff - 10.0, 10.0, 20.0, 38.0, 0.2, 0.35, is_flush_padding=True),
            SlurryFeedRecord("bay-west", "tank-nan", 9992, cutoff - 5.0, float("nan"), 20.0, 38.0, 0.2, 0.35),
            SlurryFeedRecord("bay-west", "tank-future", 9993, cutoff + 3600.0, 11.0, 21.0, 38.5, 0.21, 0.36),
        ]
        rng.shuffle(padded)

        inputs = (("single", base), ("micro", base), ("full", base), ("shuffled", shuffled), ("sharded", base), ("padded", padded))
        outcomes = tuple(self._execute_mode(mode, rows, policy) for mode, rows in inputs)
        ref = outcomes[0]
        mismatches = tuple(
            out.mode for out in outcomes[1:]
            if (out.valid_count, out.feature_checksum, out.reduction_digest, out.weights_digest, out.prediction_checksum)
            != (ref.valid_count, ref.feature_checksum, ref.reduction_digest, ref.weights_digest, ref.prediction_checksum)
        )
        return SixModeParityReport(all_equal=not mismatches, reference_mode=ref.mode, modes=outcomes, mismatches=mismatches)

    def _canonical_window_settlement(
        self,
        valid_records: Sequence[SlurryFeedRecord],
        partitions: Sequence[Sequence[SlurryFeedRecord]] | None,
    ) -> tuple[tuple[str, str, str, str], tuple[dict[str, str], ...]]:
        """Run one global-calibration, one-step settlement, optionally partitioned.

        When ``partitions`` is None the whole window is settled directly. When
        partitions are supplied they only chunk reduction/staging: the calibration
        is still fitted once over the entire canonical window and exactly one
        optimizer step is committed, which is the required batch/direct equivalence
        for constant operating conditions.
        """
        norm_svc = BiogasYieldNormService()
        reducer = TankShardReduceService()
        step_svc = MethanogenStepService()

        norm_out = norm_svc.fit_and_transform(valid_records, generation=1, epoch=1)
        norm_by_key = {rec.key: rec for rec in norm_out.records}

        accounts: list[dict[str, str]] = []
        if partitions is None:
            envelope = reducer.reduce_records(norm_out.records)
            step_svc.stage_micro_batch(norm_out.records, generation=0, epoch=1)
        else:
            norm_partitions: list[tuple[Any, ...]] = []
            for idx, part in enumerate(partitions):
                norm_part = tuple(norm_by_key[r.canonical_key] for r in part)
                norm_partitions.append(norm_part)
                part_env = reducer.reduce_records(norm_part)
                accounts.append(
                    {
                        "part_index": str(idx),
                        "record_count": str(len(norm_part)),
                        "reduction_digest": part_env.reduction_digest,
                    }
                )
            envelope = reducer.reduce_sharded_batches(norm_partitions)
            for norm_part in norm_partitions:
                step_svc.stage_micro_batch(norm_part, generation=0, epoch=1)

        receipt = step_svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
        prediction_checksum = _hash_dict(step_svc.predict_batch(norm_out.records))
        digests = (
            norm_out.feature_checksum,
            envelope.reduction_digest,
            receipt.weights.weights_digest,
            prediction_checksum,
        )
        return digests, tuple(accounts)

    def verify_batch_settlement_equivalence(
        self,
        records: Sequence[SlurryFeedRecord] | None = None,
        *,
        partitions: int = 4,
        scenario: str = "constant_regime",
        seed: int = 1517,
    ) -> BatchSettlementParityReport:
        """Assert partitioned window settlement is bit-exact equal to direct settle.

        Covers the operational ``分批结算 vs 直算`` requirement, including the
        high-temperature-offset and constant-C/N edge regimes when the caller
        supplies those records.
        """
        if partitions < 1:
            raise ValueError("partitions must be >= 1")
        base = tuple(records) if records is not None else build_synthetic_digester_feed(24, seed=seed)
        cutoff = max((r.event_ts_s for r in base), default=1_700_000_000.0)
        policy = SlurrySlicePolicy(causal_cutoff_ts_s=cutoff, shard_count=self._shard_count)
        bundle = SlurryFeedSliceService(policy).slice_records(base, policy=policy)
        ordered = sorted(bundle.valid_records, key=lambda r: r.canonical_key)

        boundaries = [round(len(ordered) * i / partitions) for i in range(partitions + 1)]
        window_parts = tuple(ordered[boundaries[i] : boundaries[i + 1]] for i in range(partitions))
        window_parts = tuple(part for part in window_parts if part)
        effective_partitions = len(window_parts)

        direct_digests, _ = self._canonical_window_settlement(ordered, None)
        partitioned_digests, accounts = self._canonical_window_settlement(ordered, window_parts)
        all_equal = direct_digests == partitioned_digests
        return BatchSettlementParityReport(
            scenario=scenario,
            record_count=len(ordered),
            partitions=effective_partitions,
            direct_feature_checksum=direct_digests[0],
            partitioned_feature_checksum=partitioned_digests[0],
            direct_reduction_digest=direct_digests[1],
            partitioned_reduction_digest=partitioned_digests[1],
            direct_weights_digest=direct_digests[2],
            partitioned_weights_digest=partitioned_digests[2],
            direct_prediction_checksum=direct_digests[3],
            partitioned_prediction_checksum=partitioned_digests[3],
            all_equal=all_equal,
            partition_accounts=accounts,
        )

    def _check_ledger_and_rollback(
        self, base_feed: Sequence[SlurryFeedRecord], reducer: TankShardReduceService
    ) -> FaultReplayCheck:
        db = DigesterCkptDbService(":memory:")
        norm_svc, step_svc, drift_svc = BiogasYieldNormService(), MethanogenStepService(), AcidosisDriftGateService()
        try:
            n1 = norm_svc.fit_and_transform(base_feed[:9], generation=1, epoch=1)
            e1 = reducer.reduce_records(n1.records)
            step_svc.stage_micro_batch(n1.records, generation=0, epoch=1)
            u1 = step_svc.commit_staged_step(expected_generation=0, target_generation=1, epoch=1)
            drift_svc.evaluate_envelope(e1, tank_mean_residuals=u1.tank_mean_residuals, generation=1, epoch=1)
            kw1 = dict(
                batch_key="replay-b1", payload_hash="hash-b1", record_count=len(n1.records),
                weights_state=step_svc.export_state(), norm_state=norm_svc.export_state(),
                drift_state=drift_svc.export_state(), reduction_summary=e1.to_dict(), reduction_digest=e1.reduction_digest,
            )
            c1 = db.commit_generation(expected_generation=0, **kw1)
            c1_dup = db.commit_generation(expected_generation=99, **kw1)
            conflict_ok = stale_ok = stale_step_ok = stale_drift_ok = False
            try:
                db.commit_generation(expected_generation=1, **{**kw1, "payload_hash": "hash-tampered"})
            except BatchKeyConflictError:
                conflict_ok = True
            try:
                db.commit_generation(expected_generation=0, **{**kw1, "batch_key": "replay-stale"})
            except OptimisticConflictError:
                stale_ok = True

            n2 = norm_svc.fit_and_transform(base_feed[9:], generation=2, epoch=1)
            e2 = reducer.reduce_records(n2.records)
            step_svc.stage_micro_batch(n2.records, generation=1, epoch=1)
            u2 = step_svc.commit_staged_step(expected_generation=1, target_generation=2, epoch=1)
            drift_svc.evaluate_envelope(e2, tank_mean_residuals=u2.tank_mean_residuals, generation=2, epoch=1)
            db.commit_generation(
                batch_key="replay-b2", payload_hash="hash-b2", expected_generation=1, record_count=len(n2.records),
                weights_state=step_svc.export_state(), norm_state=norm_svc.export_state(),
                drift_state=drift_svc.export_state(), reduction_summary=e2.to_dict(), reduction_digest=e2.reduction_digest,
            )
            step_svc.stage_micro_batch(n2.records[:2], generation=2, epoch=1)
            rb = db.rollback_to_generation(1)
            norm_svc.reset_to_snapshot(target_generation=1, new_epoch=rb.new_epoch, norm_state=rb.restored_snapshot.norm_state)
            step_svc.rollback_to_snapshot(target_generation=1, new_epoch=rb.new_epoch, weights_state=rb.restored_snapshot.weights_state)
            drift_svc.reset_to_snapshot(target_generation=1, new_epoch=rb.new_epoch, drift_state=rb.restored_snapshot.drift_state)
            try:
                step_svc.stage_micro_batch(n2.records[:1], generation=2, epoch=1)
            except GenerationFenceError:
                stale_step_ok = True
            try:
                drift_svc.evaluate_envelope(e2, tank_mean_residuals={}, generation=2, epoch=1)
            except AcidosisFenceError:
                stale_drift_ok = True
            passed = (
                c1.generation == 1 and c1_dup.idempotent_replay and conflict_ok and stale_ok
                and step_svc.staged_count == 0 and step_svc.current_weights().weights_digest == u1.weights.weights_digest
                and stale_step_ok and stale_drift_ok
            )
            return FaultReplayCheck("ledger_idempotency_and_rollback_fencing", passed, f"epoch={rb.new_epoch}, rolled_back={list(rb.rolled_back_generations)}")
        finally:
            db.close()

    def run_fault_replay(self) -> FaultReplayReport:
        """Execute end-to-end fault-injection checks covering parity, shift, weights, ledger, and rollback."""
        parity = self.verify_six_mode_parity()
        norm_svc, reducer = BiogasYieldNormService(), TankShardReduceService()
        base_feed = build_synthetic_digester_feed(18, seed=77)
        shifted_feed = build_synthetic_digester_feed(18, seed=77, temp_offset_c=1_000_000.0)
        out_a = norm_svc.fit_and_transform(base_feed, generation=1, epoch=1, commit_state=False)
        out_b = norm_svc.fit_and_transform(shifted_feed, generation=1, epoch=1, commit_state=False)
        shift_ok = out_a.feature_checksum == out_b.feature_checksum

        w_ext = compute_max_shifted_weights([980.0, 978.5, -950.0])
        weight_ok = all(math.isfinite(w) and w >= 0.0 for w in w_ext) and abs(sum(w_ext) - 1.0) < 1e-12

        env_full = reducer.reduce_records(out_a.records)
        delta = reducer.apply_retraction_delta(env_full, digester_bay="bay-east", tank_id="tank-01")
        env_truth = reducer.reduce_records([r for r in out_a.records if r.tank_address != "bay-east/tank-01"])
        retract_ok = delta.updated_digest == env_truth.reduction_digest

        checks = (
            FaultReplayCheck("six_mode_parity", parity.all_equal, f"modes={len(parity.modes)}, mismatches={list(parity.mismatches)}"),
            FaultReplayCheck("high_offset_shift_invariance", shift_ok, f"checksum_equal={shift_ok}"),
            FaultReplayCheck("extreme_score_weighting_stability", weight_ok, f"sum={sum(w_ext):.12f}"),
            FaultReplayCheck("late_tank_retraction_exact_parity", retract_ok, f"retracted={delta.retracted_count}, digest_equal={retract_ok}"),
            self._check_ledger_and_rollback(base_feed, reducer),
        )
        return FaultReplayReport(all_passed=all(c.passed for c in checks), checks=checks)

    def _measure_run(self, items: int, batches: int) -> tuple[float, float, float]:
        records = build_synthetic_digester_feed(items, seed=2026)
        slicer = SlurryFeedSliceService(SlurrySlicePolicy(shard_count=self._shard_count))
        norm_svc, reducer, step_svc = BiogasYieldNormService(), TankShardReduceService(), MethanogenStepService()
        chunk_size = max(1, (items + batches - 1) // batches)
        latencies_ms: list[float] = []

        tracemalloc.start()
        t0 = time.perf_counter()
        gen = 0
        for start in range(0, len(records), chunk_size):
            bt0 = time.perf_counter()
            bundle = slicer.slice_records(records[start : start + chunk_size])
            norm_out = norm_svc.fit_and_transform(bundle.valid_records, generation=gen + 1, epoch=1)
            reducer.reduce_records(norm_out.records)
            step_svc.stage_micro_batch(norm_out.records, generation=gen, epoch=1)
            step_svc.commit_staged_step(expected_generation=gen, target_generation=gen + 1, epoch=1)
            gen += 1
            latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
        total_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, max(0, int(math.ceil(0.95 * len(latencies_ms))) - 1))
        return total_ms, latencies_ms[p95_idx], peak_bytes / 1024.0

    def run_benchmark(self, *, items: int = 240, batches: int = 8) -> BenchmarkReport:
        """Benchmark throughput, P95 latency, and bounded O(N) peak memory growth."""
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        total_ms, p95_ms, peak_kib = self._measure_run(items, batches)
        _, _, peak_2x_kib = self._measure_run(items * 2, batches)
        throughput = (items / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0
        ratio = peak_2x_kib / max(peak_kib, 1.0)
        return BenchmarkReport(
            items=items, batches=batches, total_elapsed_ms=total_ms,
            throughput_items_per_s=throughput, p95_batch_latency_ms=p95_ms,
            peak_memory_kib=peak_kib, scaled_2x_peak_memory_kib=peak_2x_kib,
            memory_growth_ratio=ratio, linear_memory_ok=ratio <= 3.0,
        )
