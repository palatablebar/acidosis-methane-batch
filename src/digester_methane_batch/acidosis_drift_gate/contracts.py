"""Data contracts for cross-batch VFA acidosis drift gating and tank quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class AcidosisFenceError(RuntimeError):
    """Raised when a drift evaluation arrives with a stale generation or epoch."""


@dataclass(frozen=True)
class AcidosisDriftConfig:
    """Thresholds for VFA acidosis quarantine, robust outlier filtering, and drift alerts."""

    vfa_quarantine_threshold: float = 0.55
    robust_outlier_z: float = 3.5
    drift_alert_delta: float = 0.12
    optimal_temp_c: float = 38.0
    temp_penalty_scale: float = 0.08
    residual_penalty_scale: float = 2.0

    def validate(self) -> None:
        if self.vfa_quarantine_threshold <= 0.0:
            raise ValueError("vfa_quarantine_threshold must be positive")
        if self.robust_outlier_z <= 0.0:
            raise ValueError("robust_outlier_z must be positive")
        if self.drift_alert_delta <= 0.0:
            raise ValueError("drift_alert_delta must be positive")


@dataclass(frozen=True)
class TankHealthAssessment:
    """Per-tank acidosis health metrics, safe normalized weight, and quarantine flag."""

    tank_address: str
    record_count: int
    mean_vfa_ratio: float
    mean_temp_c: float
    mean_residual: float
    raw_risk_score: float
    normalized_weight: float
    quarantined: bool
    quarantine_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_address": self.tank_address,
            "record_count": self.record_count,
            "mean_vfa_ratio": self.mean_vfa_ratio,
            "mean_temp_c": self.mean_temp_c,
            "mean_residual": self.mean_residual,
            "raw_risk_score": self.raw_risk_score,
            "normalized_weight": self.normalized_weight,
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
        }


@dataclass(frozen=True)
class AcidosisGateSnapshot:
    """Persistable drift-gate baseline state for generation checkpoints and rollbacks."""

    generation: int
    epoch: int
    baseline_vfa_ratio: float | None
    quarantined_tanks: tuple[str, ...]
    drift_alert_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "epoch": self.epoch,
            "baseline_vfa_ratio": self.baseline_vfa_ratio,
            "quarantined_tanks": list(self.quarantined_tanks),
            "drift_alert_count": self.drift_alert_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcidosisGateSnapshot:
        if not data:
            return cls(
                generation=0,
                epoch=1,
                baseline_vfa_ratio=None,
                quarantined_tanks=(),
                drift_alert_count=0,
            )
        base = data.get("baseline_vfa_ratio")
        return cls(
            generation=int(data["generation"]),
            epoch=int(data["epoch"]),
            baseline_vfa_ratio=float(base) if base is not None else None,
            quarantined_tanks=tuple(str(x) for x in data.get("quarantined_tanks", [])),
            drift_alert_count=int(data.get("drift_alert_count", 0)),
        )


@dataclass(frozen=True)
class AcidosisGateVerdict:
    """Complete cross-batch drift assessment and quarantine routing verdict."""

    generation: int
    epoch: int
    status: str
    clean_mean_vfa: float
    baseline_vfa_ratio: float
    vfa_drift_delta: float
    drift_detected: bool
    quarantined_tanks: tuple[str, ...]
    tank_assessments: tuple[TankHealthAssessment, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "epoch": self.epoch,
            "status": self.status,
            "clean_mean_vfa": self.clean_mean_vfa,
            "baseline_vfa_ratio": self.baseline_vfa_ratio,
            "vfa_drift_delta": self.vfa_drift_delta,
            "drift_detected": self.drift_detected,
            "quarantined_tanks": list(self.quarantined_tanks),
            "tank_assessments": [t.to_dict() for t in self.tank_assessments],
        }
