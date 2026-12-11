"""Cross-batch VFA acidosis drift gate, overflow-safe weighting, and quarantine service."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, Mapping, Sequence

from digester_methane_batch.tank_shard_reduce.contracts import ReductionEnvelope

from .contracts import (
    AcidosisDriftConfig,
    AcidosisFenceError,
    AcidosisGateSnapshot,
    AcidosisGateVerdict,
    TankHealthAssessment,
)


def compute_max_shifted_weights(scores: Sequence[float]) -> tuple[float, ...]:
    """Compute overflow- and underflow-safe normalized exponential weights."""
    if not scores:
        return ()
    if any(not math.isfinite(val) for val in scores):
        raise ValueError("All scores for tank weighting must be finite")
    peak = max(scores)
    shifted = [0.0 if (v - peak) < -700.0 else math.exp(v - peak) for v in scores]
    total = sum(shifted)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(scores)
        return tuple(uniform for _ in scores)
    return tuple(val / total for val in shifted)


def _median_float(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 == 1 else 0.5 * (ordered[mid - 1] + ordered[mid])


class AcidosisDriftGateService:
    """Evaluates per-tank acidosis risk, quarantines acidifying tanks, and fences rollbacks."""

    def __init__(self, config: AcidosisDriftConfig | None = None) -> None:
        self._config = config or AcidosisDriftConfig()
        self._config.validate()
        self._active_generation = 0
        self._active_epoch = 1
        self._baseline_vfa_ratio: float | None = None
        self._quarantined_tanks: tuple[str, ...] = ()
        self._drift_alert_count = 0

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def baseline_vfa_ratio(self) -> float | None:
        return self._baseline_vfa_ratio

    def _check_fence(self, generation: int, epoch: int) -> None:
        if epoch < self._active_epoch:
            raise AcidosisFenceError(f"Stale inoculum epoch {epoch} < active epoch {self._active_epoch}")
        if epoch == self._active_epoch and generation < self._active_generation:
            raise AcidosisFenceError(f"Stale generation {generation} < active generation {self._active_generation}")

    def evaluate_envelope(
        self,
        envelope: ReductionEnvelope,
        *,
        tank_mean_residuals: Mapping[str, float],
        generation: int,
        epoch: int,
        commit_state: bool = True,
    ) -> AcidosisGateVerdict:
        """Score every tank, quarantine acidifying outliers, and assess cross-batch VFA drift."""
        self._check_fence(generation, epoch)
        sorted_addrs = sorted(envelope.tank_summaries)
        if not sorted_addrs:
            base = self._baseline_vfa_ratio if self._baseline_vfa_ratio is not None else 0.0
            if commit_state:
                self._active_generation, self._active_epoch, self._quarantined_tanks = generation, epoch, ()
            return AcidosisGateVerdict(generation, epoch, "empty", 0.0, round(base, 6), 0.0, False, (), ())

        mean_vfas: dict[str, float] = {}
        mean_temps: dict[str, float] = {}
        mean_res: dict[str, float] = {}
        raw_scores: list[float] = []
        for addr in sorted_addrs:
            summary = envelope.tank_summaries[addr]
            cnt = max(summary.record_count, 1)
            mvfa = float(Decimal(summary.vfa_sum) / Decimal(cnt))
            mtemp = float(Decimal(summary.temp_sum) / Decimal(cnt))
            mres = float(tank_mean_residuals.get(addr, 0.0))
            mean_vfas[addr], mean_temps[addr], mean_res[addr] = mvfa, mtemp, mres
            raw_scores.append(
                4.0 * mvfa
                + self._config.temp_penalty_scale * abs(mtemp - self._config.optimal_temp_c)
                + self._config.residual_penalty_scale * abs(mres)
            )

        weights = compute_max_shifted_weights(raw_scores)
        vfa_values = [mean_vfas[a] for a in sorted_addrs]
        vfa_med = _median_float(vfa_values)
        mad = _median_float([abs(v - vfa_med) for v in vfa_values])
        robust_scale = 1.4826 * mad if mad > 1e-9 else 0.0

        assessments: list[TankHealthAssessment] = []
        quarantined: list[str] = []
        clean_vfas: list[float] = []
        for idx, addr in enumerate(sorted_addrs):
            mvfa, mtemp, mres = mean_vfas[addr], mean_temps[addr], mean_res[addr]
            is_q, reason = False, ""
            if mvfa >= self._config.vfa_quarantine_threshold:
                is_q, reason = True, "vfa_acidosis_threshold"
            elif robust_scale > 0.0 and len(sorted_addrs) >= 3:
                if abs(mvfa - vfa_med) / robust_scale > self._config.robust_outlier_z and mvfa > vfa_med:
                    is_q, reason = True, "robust_vfa_outlier"
            (quarantined if is_q else clean_vfas).append(addr if is_q else mvfa)  # type: ignore[arg-type]
            assessments.append(
                TankHealthAssessment(
                    addr, envelope.tank_summaries[addr].record_count, round(mvfa, 6), round(mtemp, 4),
                    round(mres, 6), round(raw_scores[idx], 6), round(weights[idx], 8), is_q, reason,
                )
            )

        clean_mean_vfa = sum(clean_vfas) / len(clean_vfas) if clean_vfas else sum(vfa_values) / len(vfa_values)
        prior = self._baseline_vfa_ratio
        baseline_used = clean_mean_vfa if prior is None else prior
        delta = 0.0 if prior is None else clean_mean_vfa - prior
        drift_detected = prior is not None and abs(delta) >= self._config.drift_alert_delta
        status = "drift_alert" if drift_detected else ("quarantined" if quarantined else "nominal")

        if commit_state:
            self._active_generation, self._active_epoch = generation, epoch
            self._quarantined_tanks = tuple(quarantined)
            if prior is None:
                self._baseline_vfa_ratio = clean_mean_vfa
            elif not drift_detected:
                self._baseline_vfa_ratio = 0.7 * prior + 0.3 * clean_mean_vfa
            if drift_detected:
                self._drift_alert_count += 1

        return AcidosisGateVerdict(
            generation, epoch, status, round(clean_mean_vfa, 6), round(baseline_used, 6),
            round(delta, 6), drift_detected, tuple(quarantined), tuple(assessments),
        )

    def export_state(self) -> dict[str, Any]:
        return AcidosisGateSnapshot(
            self._active_generation, self._active_epoch, self._baseline_vfa_ratio,
            self._quarantined_tanks, self._drift_alert_count,
        ).to_dict()

    def reset_to_snapshot(
        self, *, target_generation: int, new_epoch: int, drift_state: dict[str, Any]
    ) -> AcidosisGateSnapshot:
        """Atomically restore acidosis drift baseline and epoch fence on rollback."""
        restored = AcidosisGateSnapshot.from_dict(drift_state)
        self._active_generation = target_generation
        self._active_epoch = new_epoch
        self._baseline_vfa_ratio = restored.baseline_vfa_ratio
        self._quarantined_tanks = restored.quarantined_tanks
        self._drift_alert_count = restored.drift_alert_count
        return AcidosisGateSnapshot(
            self._active_generation, self._active_epoch, self._baseline_vfa_ratio,
            self._quarantined_tanks, self._drift_alert_count,
        )
