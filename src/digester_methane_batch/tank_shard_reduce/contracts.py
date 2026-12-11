"""Data contracts for balanced pairwise Decimal tree reduction and tank retractions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ReductionRetractionError(RuntimeError):
    """Raised when retracting a tank that is absent from a reduction envelope."""


@dataclass(frozen=True)
class TreeReduceConfig:
    """Precision and formatting rules for pairwise tree reduction."""

    decimal_precision: int = 32
    output_quantize: str = "1e-24"

    def validate(self) -> None:
        if self.decimal_precision < 16:
            raise ValueError("decimal_precision must be >= 16")


@dataclass(frozen=True)
class TankShardSummary:
    """Exact per-tank sufficient statistics supporting lossless late retraction."""

    digester_bay: str
    tank_id: str
    record_count: int
    feature_sums: tuple[str, str, str, str]
    feature_sq_sums: tuple[str, str, str, str]
    target_sum: str
    target_sq_sum: str
    cross_feature_target: tuple[str, str, str, str]
    vfa_sum: str
    temp_sum: str

    @property
    def tank_address(self) -> str:
        return f"{self.digester_bay}/{self.tank_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "digester_bay": self.digester_bay,
            "tank_id": self.tank_id,
            "record_count": self.record_count,
            "feature_sums": list(self.feature_sums),
            "feature_sq_sums": list(self.feature_sq_sums),
            "target_sum": self.target_sum,
            "target_sq_sum": self.target_sq_sum,
            "cross_feature_target": list(self.cross_feature_target),
            "vfa_sum": self.vfa_sum,
            "temp_sum": self.temp_sum,
        }


@dataclass(frozen=True)
class ReductionEnvelope:
    """Order-invariant global reduction envelope over canonically sorted digester records."""

    record_count: int
    feature_sums: tuple[str, str, str, str]
    feature_sq_sums: tuple[str, str, str, str]
    target_sum: str
    target_sq_sum: str
    cross_feature_target: tuple[str, str, str, str]
    tank_summaries: dict[str, TankShardSummary]
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_count": self.record_count,
            "feature_sums": list(self.feature_sums),
            "feature_sq_sums": list(self.feature_sq_sums),
            "target_sum": self.target_sum,
            "target_sq_sum": self.target_sq_sum,
            "cross_feature_target": list(self.cross_feature_target),
            "tank_summaries": {
                k: v.to_dict() for k, v in sorted(self.tank_summaries.items())
            },
            "reduction_digest": self.reduction_digest,
        }


@dataclass(frozen=True)
class RetractionDelta:
    """Audit delta produced when subtracting a late-retracted tank from an envelope."""

    digester_bay: str
    tank_id: str
    retracted_count: int
    previous_digest: str
    updated_digest: str
    updated_envelope: ReductionEnvelope

    def to_dict(self) -> dict[str, Any]:
        return {
            "digester_bay": self.digester_bay,
            "tank_id": self.tank_id,
            "retracted_count": self.retracted_count,
            "previous_digest": self.previous_digest,
            "updated_digest": self.updated_digest,
        }
