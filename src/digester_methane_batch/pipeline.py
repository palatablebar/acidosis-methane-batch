"""End-to-end orchestration for anaerobic digester batch invariance and rollback fencing."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping

from .acidosis_drift_gate import AcidosisDriftConfig, AcidosisDriftGateService
from .biogas_yield_norm import (
    BiogasYieldNormService,
    NormCalibration,
    NormConfig,
)
from .digester_ckpt_db import DigesterCkptDbService
from .methane_parity_kit import (
    MethaneParityKitService,
    SixModeParityReport,
)
from .methanogen_step import MethanogenStepConfig, MethanogenStepService
from .slurry_feed_slice import (
    SlurryFeedRecord,
    SlurryFeedSliceService,
    SlurrySlicePolicy,
    parse_slurry_record,
)
from .tank_shard_reduce import (
    ReductionEnvelope,
    TankShardReduceService,
    TreeReduceConfig,
)


@dataclass(frozen=True)
class DigesterPipelineConfig:
    """Unified runtime configuration across all seven pipeline subsystems."""

    db_path: str = ":memory:"
    shard_count: int = 4
    decimal_precision: int = 32
    min_scale_floor: str = "1e-12"
    base_learning_rate: str = "0.08"
    decay_rate: str = "0.92"
    l2_weight_decay: str = "0.005"
    gradient_clip_norm: str = "2.5"
    vfa_quarantine_threshold: float = 0.55
    robust_outlier_z: float = 3.5
    drift_alert_delta: float = 0.12
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
    # Formal-model routing: tanks flagged by the acidosis gate are excluded from
    # the weight update and formal calibration while remaining visible to the
    # monitoring/audit plane. ``min_formal_samples`` is the healthy-record floor
    # below which the formal weights are frozen (thin-sample jitter guard).
    acid_quarantine_routing: bool = True
    min_formal_samples: int = 1


def load_default_config(db_path: str = ":memory:") -> DigesterPipelineConfig:
    """Load defaults from config/defaults.json if available, else return built-in defaults."""
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if not cfg_path.exists():
        return DigesterPipelineConfig(db_path=db_path)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return DigesterPipelineConfig(
        db_path=db_path,
        shard_count=int(raw.get("shard_count", 4)),
        decimal_precision=int(raw.get("decimal_precision", 32)),
        min_scale_floor=str(raw.get("min_scale_floor", "1e-12")),
        base_learning_rate=str(raw.get("base_learning_rate", "0.08")),
        decay_rate=str(raw.get("decay_rate", "0.92")),
        l2_weight_decay=str(raw.get("l2_weight_decay", "0.005")),
        gradient_clip_norm=str(raw.get("gradient_clip_norm", "2.5")),
        vfa_quarantine_threshold=float(raw.get("vfa_quarantine_threshold", 0.55)),
        robust_outlier_z=float(raw.get("robust_outlier_z", 3.5)),
        drift_alert_delta=float(raw.get("drift_alert_delta", 0.12)),
        sentinel_values=tuple(
            float(x) for x in raw.get("sentinel_values", [-999.0, -9999.0, 99999.0])
        ),
        acid_quarantine_routing=bool(raw.get("acid_quarantine_routing", True)),
        min_formal_samples=int(raw.get("min_formal_samples", 1)),
    )


def _compute_payload_hash(records: list[SlurryFeedRecord]) -> str:
    canonical_rows = sorted(
        (rec.canonical_key.as_token(), rec.to_dict()) for rec in records
    )
    encoded = json.dumps(canonical_rows, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# Tiered operational rulings for the acidosis-routed settlement path.
ROUTING_RULINGS: dict[str, str] = {
    "nominal": "工况正常：全部有效罐区记录进入正式产甲烷模型",
    "quarantined_continue": (
        "酸化罐已隔离：正式权重仅由健康罐样本结算，罐区不停机、发电调度不中断"
    ),
    "thin_sample_hold": (
        "健康样本数低于最小阈值：冻结正式权重以抑制小样本抖动，监测/漂移基线与告警继续"
    ),
    "all_quarantined_hold": (
        "全部罐区被酸化隔离：正式模型冻结于上一稳定代，调度继续使用末次稳定权重并升级告警"
    ),
    "routing_disabled": "隔离路由已关闭：全部记录进入正式模型，酸化罐仅保留监测标记",
}


def _chunk_records(records: tuple[Any, ...] | list[Any], chunk_size: int | None) -> tuple[tuple[Any, ...], ...]:
    if not chunk_size or chunk_size <= 0:
        return (tuple(records),)
    return tuple(tuple(records[i : i + chunk_size]) for i in range(0, len(records), chunk_size))


class DigesterMethanePipeline:
    """Coordinates slicing, scaling, pairwise reduction, regression, drift gating, and WAL ledger."""

    def __init__(self, config: DigesterPipelineConfig | None = None) -> None:
        self._config = config or load_default_config()
        self._lock = threading.RLock()
        self._slicer = SlurryFeedSliceService(
            SlurrySlicePolicy(
                shard_count=self._config.shard_count,
                sentinel_values=self._config.sentinel_values,
            )
        )
        self._norm = BiogasYieldNormService(
            NormConfig(
                decimal_precision=self._config.decimal_precision,
                min_scale_floor=Decimal(self._config.min_scale_floor),
            )
        )
        self._reducer = TankShardReduceService(
            TreeReduceConfig(decimal_precision=self._config.decimal_precision)
        )
        self._step = MethanogenStepService(
            MethanogenStepConfig(
                base_learning_rate=Decimal(self._config.base_learning_rate),
                decay_rate=Decimal(self._config.decay_rate),
                l2_weight_decay=Decimal(self._config.l2_weight_decay),
                gradient_clip_norm=Decimal(self._config.gradient_clip_norm),
                decimal_precision=self._config.decimal_precision,
            )
        )
        self._drift = AcidosisDriftGateService(
            AcidosisDriftConfig(
                vfa_quarantine_threshold=self._config.vfa_quarantine_threshold,
                robust_outlier_z=self._config.robust_outlier_z,
                drift_alert_delta=self._config.drift_alert_delta,
            )
        )
        self._ledger = DigesterCkptDbService(self._config.db_path)
        self._parity = MethaneParityKitService(shard_count=self._config.shard_count)
        # Audit-plane envelopes keyed by persisted generation: every valid
        # telemetry row including quarantined tanks, used by late retraction and
        # reconciliation. Formal envelopes exclude gate-quarantined tanks.
        self._envelopes: dict[int, ReductionEnvelope] = {}
        self._formal_envelopes: dict[int, ReductionEnvelope] = {}
        self._last_routing: dict[str, Any] | None = None
        self._hydrate_from_ledger()

    def _hydrate_from_ledger(self) -> None:
        head = self._ledger.get_active_head()
        epoch = self._ledger.current_epoch()
        self._norm.reset_to_snapshot(
            target_generation=head.generation,
            new_epoch=epoch,
            norm_state=head.norm_state,
        )
        self._step.rollback_to_snapshot(
            target_generation=head.generation,
            new_epoch=epoch,
            weights_state=head.weights_state,
        )
        self._drift.reset_to_snapshot(
            target_generation=head.generation,
            new_epoch=epoch,
            drift_state=head.drift_state,
        )

    def close(self) -> None:
        with self._lock:
            self._ledger.close()

    def commit_batch(
        self,
        *,
        batch_key: str,
        raw_records: Iterable[SlurryFeedRecord | Mapping[str, Any]],
        expected_generation: int | None = None,
        causal_cutoff_ts_s: float | None = None,
        micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Ingest, normalize, reduce, update weights, gate drift, and commit atomically.

        The commit runs two planes that share one canonical intake slice:

        * the **audit/monitoring plane** reduces every valid record (including
          gate-flagged acidifying tanks) so the drift gate keeps full visibility
          and late retraction stays reconciliable;
        * the **formal modeling plane** fits its calibration and applies the
          gradient step only to tanks the gate did not quarantine, so an acid
          tank flagged by monitoring can never bias the formal weights.
        """
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        with self._lock:
            parsed = [parse_slurry_record(item) for item in raw_records]
            return self._commit_parsed_batch(
                batch_key=batch_key,
                parsed=parsed,
                expected_generation=expected_generation,
                causal_cutoff_ts_s=causal_cutoff_ts_s,
                micro_batch_size=micro_batch_size,
            )

    def settle_batch_window(
        self,
        *,
        window_key: str,
        batches: Iterable[Iterable[SlurryFeedRecord | Mapping[str, Any]]],
        expected_generation: int | None = None,
        causal_cutoff_ts_s: float | None = None,
        micro_batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Settle one constant-regime window delivered as multiple tank/zone batches.

        All parts are parsed and canonically merged before a single global
        calibration fit and a single canonical gradient step, so partitioning the
        same steady-state window into batches is bit-exact equivalent to one
        direct ``commit_batch`` over the union. Per-part settlement accounts are
        returned as reconciliation evidence. Exactly one ledger generation is
        persisted for the whole window.
        """
        if not window_key or not window_key.strip():
            raise ValueError("window_key must be non-empty")

        part_parsed: list[list[SlurryFeedRecord]] = []
        flattened: list[SlurryFeedRecord] = []
        for part in batches:
            rows = [parse_slurry_record(item) for item in part]
            part_parsed.append(rows)
            flattened.extend(rows)

        with self._lock:
            response = self._commit_parsed_batch(
                batch_key=window_key,
                parsed=flattened,
                expected_generation=expected_generation,
                causal_cutoff_ts_s=causal_cutoff_ts_s,
                micro_batch_size=micro_batch_size,
            )
            policy = SlurrySlicePolicy(
                causal_cutoff_ts_s=causal_cutoff_ts_s,
                shard_count=self._config.shard_count,
                sentinel_values=self._config.sentinel_values,
            )
            cal = NormCalibration.from_dict(response["normalization"]["calibration"])
            accounts: list[dict[str, Any]] = []
            for idx, rows in enumerate(part_parsed):
                part_bundle = self._slicer.slice_records(rows, policy=policy)
                account: dict[str, Any] = {
                    "part_index": idx,
                    "received_count": len(rows),
                    "valid_count": len(part_bundle.valid_records),
                    "dropped": part_bundle.stats.to_dict(),
                }
                if not cal.is_empty and part_bundle.valid_records:
                    part_norm = self._norm.transform_records(part_bundle.valid_records, cal)
                    part_env = self._reducer.reduce_records(part_norm.records)
                    account["reduction_digest"] = part_env.reduction_digest
                    account["record_count"] = part_env.record_count
                else:
                    account["reduction_digest"] = self._reducer.reduce_records([]).reduction_digest
                    account["record_count"] = 0
                accounts.append(account)
            response["window_partition_count"] = len(part_parsed)
            response["window_accounts"] = accounts
            return response

    def _commit_parsed_batch(
        self,
        *,
        batch_key: str,
        parsed: list[SlurryFeedRecord],
        expected_generation: int | None,
        causal_cutoff_ts_s: float | None,
        micro_batch_size: int | None,
    ) -> dict[str, Any]:
        payload_hash = _compute_payload_hash(parsed)
        head = self._ledger.get_active_head()
        active_epoch = self._ledger.current_epoch()
        target_expected = (
            head.generation if expected_generation is None else int(expected_generation)
        )
        # Allocate the prospective label with the same MAX+1 rule the ledger uses
        # (rolled-back generations retain their rows), keeping module fences and
        # persisted generation identity aligned after rollback reconciliation.
        prospective_gen = self._ledger.next_generation()

        # Capture rollback snapshot in case the ledger rejects or replays idempotently
        prev_norm = self._norm.export_state()
        prev_weights = self._step.export_state()
        prev_drift = self._drift.export_state()

        policy = SlurrySlicePolicy(
            causal_cutoff_ts_s=causal_cutoff_ts_s,
            shard_count=self._config.shard_count,
            sentinel_values=self._config.sentinel_values,
        )
        bundle = self._slicer.slice_records(parsed, policy=policy)

        # One global calibration over the complete canonical intake. Its
        # normalized records and reduction envelope serve the audit/monitoring
        # plane and, when no tank is routed out, the formal plane directly —
        # preserving the original single-pass cost and bit-exact behavior.
        norm_out = self._norm.fit_and_transform(
            bundle.valid_records, generation=prospective_gen, epoch=active_epoch
        )
        full_chunks = _chunk_records(norm_out.records, micro_batch_size)
        audit_envelope = self._reducer.reduce_sharded_batches(full_chunks)

        # Read-only pre-routing verdict: quarantine rules depend only on per-tank
        # VFA statistics, so this set is identical to the committed verdict below.
        pre_verdict = self._drift.evaluate_envelope(
            audit_envelope,
            tank_mean_residuals={},
            generation=prospective_gen,
            epoch=active_epoch,
            commit_state=False,
        )
        quarantined = tuple(sorted(pre_verdict.quarantined_tanks))
        quarantined_set = set(quarantined)

        # ---- Formal modeling plane: route quarantined tanks out of the model ----
        routing_enabled = bool(self._config.acid_quarantine_routing)
        if routing_enabled and quarantined_set:
            formal_records = tuple(
                rec for rec in bundle.valid_records if rec.tank_address not in quarantined_set
            )
            if len(formal_records) < max(0, int(self._config.min_formal_samples)):
                mode = (
                    "all_quarantined_hold"
                    if not formal_records
                    else "thin_sample_hold"
                )
            else:
                mode = "quarantined_continue"
        elif quarantined_set:
            formal_records = bundle.valid_records
            mode = "routing_disabled"
        else:
            formal_records = bundle.valid_records
            mode = "nominal"

        formal_envelope: ReductionEnvelope | None = None
        formal_feature_checksum: str | None = None
        if mode in ("thin_sample_hold", "all_quarantined_hold"):
            # Jitter/safety guard: the full-batch fit above advanced the active
            # calibration; roll it back to the captured last-stable snapshot so
            # the persisted formal calibration is frozen too. Advance the
            # optimizer fence with an empty staged step so ledger head and module
            # fencing stay aligned; weights are carried forward unchanged.
            self._norm.reset_to_snapshot(
                target_generation=head.generation,
                new_epoch=active_epoch,
                norm_state=prev_norm,
            )
            step_receipt = self._step.commit_staged_step(
                expected_generation=head.generation,
                target_generation=prospective_gen,
                epoch=active_epoch,
            )
            normalization_summary: dict[str, Any] = {
                "calibration": self._norm.export_state(),
                "record_count": len(bundle.valid_records),
                "feature_checksum": None,
                "held": True,
                "hold_reason": mode,
            }
        elif mode == "quarantined_continue":
            # Re-fit the formal calibration on gate-clean healthy records so the
            # persisted formal model is exactly the direct healthy settlement.
            formal_norm = self._norm.fit_and_transform(
                formal_records, generation=prospective_gen, epoch=active_epoch
            )
            formal_chunks = _chunk_records(formal_norm.records, micro_batch_size)
            formal_envelope = self._reducer.reduce_sharded_batches(formal_chunks)
            formal_feature_checksum = formal_norm.feature_checksum
            for chunk in formal_chunks:
                self._step.stage_micro_batch(
                    chunk, generation=head.generation, epoch=active_epoch
                )
            step_receipt = self._step.commit_staged_step(
                expected_generation=head.generation,
                target_generation=prospective_gen,
                epoch=active_epoch,
            )
            normalization_summary = formal_norm.to_summary()
        else:
            # nominal or routing-disabled: the complete intake is the formal set
            # and the single full-batch calibration/step is the direct result.
            formal_envelope = audit_envelope
            formal_feature_checksum = norm_out.feature_checksum
            for chunk in full_chunks:
                self._step.stage_micro_batch(
                    chunk, generation=head.generation, epoch=active_epoch
                )
            step_receipt = self._step.commit_staged_step(
                expected_generation=head.generation,
                target_generation=prospective_gen,
                epoch=active_epoch,
            )
            normalization_summary = norm_out.to_summary()

        # Commit the authoritative monitoring verdict (drift baseline, quarantine
        # state, alert count) against the complete audit envelope.
        verdict = self._drift.evaluate_envelope(
            audit_envelope,
            tank_mean_residuals=step_receipt.tank_mean_residuals,
            generation=prospective_gen,
            epoch=active_epoch,
        )

        try:
            commit_receipt = self._ledger.commit_generation(
                batch_key=batch_key,
                payload_hash=payload_hash,
                expected_generation=target_expected,
                record_count=audit_envelope.record_count,
                weights_state=self._step.export_state(),
                norm_state=self._norm.export_state(),
                drift_state=self._drift.export_state(),
                reduction_summary=audit_envelope.to_dict(),
                reduction_digest=audit_envelope.reduction_digest,
            )
        except Exception:
            self._restore_in_memory(
                head.generation, active_epoch, prev_norm, prev_weights, prev_drift
            )
            raise

        routing_summary = {
            "mode": mode,
            "ruling": ROUTING_RULINGS[mode],
            "acid_quarantine_routing": routing_enabled,
            "quarantined_tanks": list(quarantined),
            "quarantine_reasons": {
                assessment.tank_address: assessment.quarantine_reason
                for assessment in verdict.tank_assessments
                if assessment.quarantined
            },
            "audit_record_count": audit_envelope.record_count,
            "formal_record_count": len(formal_records),
            "excluded_record_count": audit_envelope.record_count - len(formal_records),
            "healthy_tank_count": len({rec.tank_address for rec in formal_records}),
            "min_formal_samples": int(self._config.min_formal_samples),
            "formal_feature_checksum": formal_feature_checksum,
            "formal_reduction_digest": (
                formal_envelope.reduction_digest if formal_envelope is not None else None
            ),
            "formal_weights_digest": step_receipt.weights.weights_digest,
            "step_sample_count": step_receipt.sample_count,
            "ledger_generation": commit_receipt.generation,
            "epoch": active_epoch,
        }

        if commit_receipt.idempotent_replay:
            self._restore_in_memory(
                head.generation, active_epoch, prev_norm, prev_weights, prev_drift
            )
        else:
            # The audit envelope stays cached for the late-retraction channel; the
            # formal envelope is retained for reconciliation evidence.
            self._envelopes[commit_receipt.generation] = audit_envelope
            if formal_envelope is not None:
                self._formal_envelopes[commit_receipt.generation] = formal_envelope
            self._last_routing = routing_summary

        return {
            "commit": commit_receipt.to_dict(),
            "slice": bundle.to_summary(),
            "normalization": normalization_summary,
            "reduction_digest": audit_envelope.reduction_digest,
            "formal_reduction_digest": (
                formal_envelope.reduction_digest if formal_envelope is not None else None
            ),
            "step": step_receipt.to_dict(),
            "drift_gate": verdict.to_dict(),
            "settlement_routing": routing_summary,
        }

    def _restore_in_memory(
        self,
        generation: int,
        epoch: int,
        norm_state: dict[str, Any],
        weights_state: dict[str, Any],
        drift_state: dict[str, Any],
    ) -> None:
        self._norm.reset_to_snapshot(
            target_generation=generation, new_epoch=epoch, norm_state=norm_state
        )
        self._step.rollback_to_snapshot(
            target_generation=generation, new_epoch=epoch, weights_state=weights_state
        )
        self._drift.reset_to_snapshot(
            target_generation=generation, new_epoch=epoch, drift_state=drift_state
        )

    def retract_tank(
        self,
        *,
        digester_bay: str,
        tank_id: str,
        reason: str = "late_acidosis_retraction",
    ) -> dict[str, Any]:
        """Subtract a late-retracted tank from the head envelope and audit in SQLite."""
        with self._lock:
            head = self._ledger.get_active_head()
            if head.generation not in self._envelopes:
                raise ValueError(
                    f"No cached reduction envelope for active generation {head.generation}"
                )
            delta = self._reducer.apply_retraction_delta(
                self._envelopes[head.generation],
                digester_bay=digester_bay,
                tank_id=tank_id,
            )
            self._envelopes[head.generation] = delta.updated_envelope
            entry = self._ledger.record_retraction(
                generation=head.generation,
                digester_bay=digester_bay,
                tank_id=tank_id,
                reason=reason,
                delta_payload=delta.to_dict(),
            )
            return {
                "retraction": entry.to_dict(),
                "delta": delta.to_dict(),
            }

    def rollback_version(self, target_generation: int) -> dict[str, Any]:
        """Atomically roll back ledger and reset norm, gradient buffer, and drift gate."""
        with self._lock:
            receipt = self._ledger.rollback_to_generation(target_generation)
            snap = receipt.restored_snapshot
            self._restore_in_memory(
                target_generation,
                receipt.new_epoch,
                snap.norm_state,
                snap.weights_state,
                snap.drift_state,
            )
            self._envelopes = {
                gen: env
                for gen, env in self._envelopes.items()
                if gen <= target_generation
            }
            self._formal_envelopes = {
                gen: env
                for gen, env in self._formal_envelopes.items()
                if gen <= target_generation
            }
            self._last_routing = None
            return receipt.to_dict()

    def query_state(self) -> dict[str, Any]:
        """Return a consistent snapshot of the ledger head and all stateful subsystems."""
        with self._lock:
            head = self._ledger.get_active_head()
            active_gens = self._ledger.list_generations(active_only=True)
            retractions = self._ledger.list_retractions()
            return {
                "head_generation": head.generation,
                "active_epoch": self._ledger.current_epoch(),
                "journal_mode": self._ledger.journal_mode(),
                "active_generation_count": len(active_gens),
                "retraction_count": len(retractions),
                "staged_gradient_count": self._step.staged_count,
                "weights": self._step.export_state(),
                "calibration": self._norm.export_state(),
                "drift_gate": self._drift.export_state(),
                "last_settlement_routing": self._last_routing,
                "reduction_digest": head.reduction_digest,
            }

    def run_parity_audit(
        self,
        raw_records: Iterable[SlurryFeedRecord | Mapping[str, Any]] | None = None,
        *,
        seed: int = 1517,
    ) -> SixModeParityReport:
        """Run six-mode batch invariance verification."""
        if raw_records is not None:
            parsed = [parse_slurry_record(item) for item in raw_records]
            return self._parity.verify_six_mode_parity(parsed, seed=seed)
        return self._parity.verify_six_mode_parity(seed=seed)
