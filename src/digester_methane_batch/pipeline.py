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
from .biogas_yield_norm import BiogasYieldNormService, NormConfig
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
    )


def _compute_payload_hash(records: list[SlurryFeedRecord]) -> str:
    canonical_rows = sorted(
        (rec.canonical_key.as_token(), rec.to_dict()) for rec in records
    )
    encoded = json.dumps(canonical_rows, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
        self._envelopes: dict[int, ReductionEnvelope] = {}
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
        """Ingest, normalize, reduce, update weights, gate drift, and commit atomically."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")

        with self._lock:
            parsed = [parse_slurry_record(item) for item in raw_records]
            payload_hash = _compute_payload_hash(parsed)
            head = self._ledger.get_active_head()
            active_epoch = self._ledger.current_epoch()
            target_expected = (
                head.generation if expected_generation is None else int(expected_generation)
            )
            prospective_gen = head.generation + 1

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
            norm_out = self._norm.fit_and_transform(
                bundle.valid_records, generation=prospective_gen, epoch=active_epoch
            )

            if micro_batch_size and micro_batch_size > 0:
                chunks = tuple(
                    norm_out.records[i : i + micro_batch_size]
                    for i in range(0, len(norm_out.records), micro_batch_size)
                )
                envelope = self._reducer.reduce_sharded_batches(chunks)
                for chunk in chunks:
                    self._step.stage_micro_batch(
                        chunk, generation=head.generation, epoch=active_epoch
                    )
            else:
                envelope = self._reducer.reduce_records(norm_out.records)
                self._step.stage_micro_batch(
                    norm_out.records, generation=head.generation, epoch=active_epoch
                )

            step_receipt = self._step.commit_staged_step(
                expected_generation=head.generation,
                target_generation=prospective_gen,
                epoch=active_epoch,
            )
            verdict = self._drift.evaluate_envelope(
                envelope,
                tank_mean_residuals=step_receipt.tank_mean_residuals,
                generation=prospective_gen,
                epoch=active_epoch,
            )

            try:
                commit_receipt = self._ledger.commit_generation(
                    batch_key=batch_key,
                    payload_hash=payload_hash,
                    expected_generation=target_expected,
                    record_count=envelope.record_count,
                    weights_state=self._step.export_state(),
                    norm_state=self._norm.export_state(),
                    drift_state=self._drift.export_state(),
                    reduction_summary=envelope.to_dict(),
                    reduction_digest=envelope.reduction_digest,
                )
            except Exception:
                self._restore_in_memory(
                    head.generation, active_epoch, prev_norm, prev_weights, prev_drift
                )
                raise

            if commit_receipt.idempotent_replay:
                self._restore_in_memory(
                    head.generation, active_epoch, prev_norm, prev_weights, prev_drift
                )
            else:
                self._envelopes[commit_receipt.generation] = envelope

            return {
                "commit": commit_receipt.to_dict(),
                "slice": bundle.to_summary(),
                "normalization": norm_out.to_summary(),
                "reduction_digest": envelope.reduction_digest,
                "step": step_receipt.to_dict(),
                "drift_gate": verdict.to_dict(),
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
