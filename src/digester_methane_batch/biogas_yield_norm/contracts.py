"""Data contracts for median-anchored offset-invariant biogas feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from digester_methane_batch.slurry_feed_slice.contracts import FEATURE_NAMES, CanonicalFeedKey


class NormFenceError(RuntimeError):
    """Raised when a normalization call targets a stale generation or epoch."""


@dataclass(frozen=True)
class NormConfig:
    """Precision and numerical guard configuration for feature scaling."""

    decimal_precision: int = 32
    min_scale_floor: Decimal = Decimal("1e-12")
    output_quantize: str = "1e-12"

    def validate(self) -> None:
        if self.decimal_precision < 16:
            raise ValueError("decimal_precision must be >= 16")
        if self.min_scale_floor <= Decimal("0"):
            raise ValueError("min_scale_floor must be positive")


@dataclass(frozen=True)
class NormCalibration:
    """Immutable median-anchored scaling parameters for a generation."""

    generation: int
    epoch: int
    sample_count: int
    is_empty: bool
    feature_names: tuple[str, ...]
    medians: tuple[str, ...]
    scales: tuple[str, ...]
    constant_mask: tuple[bool, ...]
    calibration_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "epoch": self.epoch,
            "sample_count": self.sample_count,
            "is_empty": self.is_empty,
            "feature_names": list(self.feature_names),
            "medians": list(self.medians),
            "scales": list(self.scales),
            "constant_mask": list(self.constant_mask),
            "calibration_digest": self.calibration_digest,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormCalibration:
        if not data:
            return cls(0, 1, 0, True, FEATURE_NAMES, ("0",) * 4, ("0",) * 4, (True,) * 4, "empty-genesis")
        return cls(
            generation=int(data["generation"]),
            epoch=int(data["epoch"]),
            sample_count=int(data["sample_count"]),
            is_empty=bool(data["is_empty"]),
            feature_names=tuple(data.get("feature_names", FEATURE_NAMES)),
            medians=tuple(str(v) for v in data["medians"]),
            scales=tuple(str(v) for v in data["scales"]),
            constant_mask=tuple(bool(v) for v in data["constant_mask"]),
            calibration_digest=str(data["calibration_digest"]),
        )


@dataclass(frozen=True)
class NormalizedSlurryRecord:
    """Canonically keyed telemetry record carrying exact normalized Decimal features."""

    key: CanonicalFeedKey
    tank_address: str
    event_ts_s: float
    normalized_features: tuple[Decimal, Decimal, Decimal, Decimal]
    target_yield: Decimal
    raw_vfa_alk_ratio: float
    raw_tank_temp_c: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key.to_dict(),
            "tank_address": self.tank_address,
            "event_ts_s": self.event_ts_s,
            "normalized_features": [str(x) for x in self.normalized_features],
            "target_yield": str(self.target_yield),
            "raw_vfa_alk_ratio": self.raw_vfa_alk_ratio,
            "raw_tank_temp_c": self.raw_tank_temp_c,
        }


@dataclass(frozen=True)
class NormBatchOutput:
    """Normalized records paired with the exact calibration snapshot used."""

    calibration: NormCalibration
    records: tuple[NormalizedSlurryRecord, ...]
    feature_checksum: str

    def to_summary(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration.to_dict(),
            "record_count": len(self.records),
            "feature_checksum": self.feature_checksum,
        }
