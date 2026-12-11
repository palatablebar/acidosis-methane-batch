"""Data contracts for anaerobic digester slurry feed telemetry intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FEATURE_NAMES: tuple[str, str, str, str] = (
    "volatile_solids_pct",
    "cn_ratio",
    "tank_temp_c",
    "vfa_alk_ratio",
)


@dataclass(frozen=True, order=True)
class CanonicalFeedKey:
    """Stable composite ordering key for slurry feed records."""

    digester_bay: str
    tank_id: str
    feed_seq: int

    def as_token(self) -> str:
        return f"{self.digester_bay}|{self.tank_id}|{self.feed_seq}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlurryFeedRecord:
    """Single anaerobic digester feed micro-batch telemetry observation."""

    digester_bay: str
    tank_id: str
    feed_seq: int
    event_ts_s: float
    volatile_solids_pct: float
    cn_ratio: float
    tank_temp_c: float
    vfa_alk_ratio: float
    methane_yield_m3_per_kg_vs: float
    is_flush_padding: bool = False
    batch_tag: str = ""

    @property
    def canonical_key(self) -> CanonicalFeedKey:
        return CanonicalFeedKey(self.digester_bay, self.tank_id, self.feed_seq)

    @property
    def tank_address(self) -> str:
        return f"{self.digester_bay}/{self.tank_id}"

    def feature_tuple(self) -> tuple[float, float, float, float]:
        return (self.volatile_solids_pct, self.cn_ratio, self.tank_temp_c, self.vfa_alk_ratio)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SlurrySlicePolicy:
    """Filtering and sharding rules applied during telemetry slicing."""

    causal_cutoff_ts_s: float | None = None
    min_retention_ts_s: float | None = None
    shard_count: int = 4
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
    allow_negative_yield: bool = False

    def validate(self) -> None:
        if self.shard_count < 1:
            raise ValueError("shard_count must be >= 1")
        if (
            self.causal_cutoff_ts_s is not None
            and self.min_retention_ts_s is not None
            and self.min_retention_ts_s > self.causal_cutoff_ts_s
        ):
            raise ValueError("min_retention_ts_s cannot exceed causal_cutoff_ts_s")


@dataclass(frozen=True)
class SlurrySliceStats:
    """Accounting metrics for filtered and retained telemetry rows."""

    total_received: int
    valid_count: int
    dropped_padding: int
    dropped_nonfinite: int
    dropped_sentinel: int
    dropped_future: int
    dropped_expired: int
    dropped_duplicate: int
    dropped_invalid_yield: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class SlurrySliceBundle:
    """Canonicalized and deterministically sharded feed telemetry bundle."""

    valid_records: tuple[SlurryFeedRecord, ...]
    shards: dict[int, tuple[SlurryFeedRecord, ...]]
    stats: SlurrySliceStats
    causal_cutoff_ts_s: float | None = None
    shard_count: int = 4
    rejected_keys: tuple[str, ...] = field(default_factory=tuple)

    def to_summary(self) -> dict[str, Any]:
        return {
            "valid_count": len(self.valid_records),
            "shard_sizes": {str(k): len(v) for k, v in sorted(self.shards.items())},
            "causal_cutoff_ts_s": self.causal_cutoff_ts_s,
            "stats": self.stats.to_dict(),
        }
