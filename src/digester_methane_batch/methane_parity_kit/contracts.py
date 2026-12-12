"""Data contracts for six-mode parity checks, fault-replay audits, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModeParityOutcome:
    """Captured digests and sample counts for a single execution mode."""

    mode: str
    valid_count: int
    feature_checksum: str
    reduction_digest: str
    weights_digest: str
    prediction_checksum: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SixModeParityReport:
    """Cross-mode parity comparison across single/micro/full/shuffled/sharded/padded runs."""

    all_equal: bool
    reference_mode: str
    modes: tuple[ModeParityOutcome, ...]
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_equal": self.all_equal,
            "reference_mode": self.reference_mode,
            "modes": [m.to_dict() for m in self.modes],
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class FaultReplayCheck:
    """Single fault-injection scenario result."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregate result of the fault-replay verification harness."""

    all_passed: bool
    checks: tuple[FaultReplayCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "passed_count": sum(1 for c in self.checks if c.passed),
            "total_count": len(self.checks),
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, P95 latency, and tracemalloc peak memory metrics."""

    items: int
    batches: int
    total_elapsed_ms: float
    throughput_items_per_s: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    scaled_2x_peak_memory_kib: float
    memory_growth_ratio: float
    linear_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batches": self.batches,
            "total_elapsed_ms": round(self.total_elapsed_ms, 3),
            "throughput_items_per_s": round(self.throughput_items_per_s, 2),
            "p95_batch_latency_ms": round(self.p95_batch_latency_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "scaled_2x_peak_memory_kib": round(self.scaled_2x_peak_memory_kib, 2),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
            "linear_memory_ok": self.linear_memory_ok,
        }


@dataclass(frozen=True)
class BatchSettlementParityReport:
    """Direct-vs-partitioned window settlement equivalence evidence.

    Both sides fit ONE global calibration over the whole window and apply one
    canonical gradient step; the partitioned side only stages/reduces the same
    canonical records in separate batch groups. Equality of all four digests is
    the ``分批结果须与直算等价`` guarantee for constant operating conditions.
    """

    scenario: str
    record_count: int
    partitions: int
    direct_feature_checksum: str
    partitioned_feature_checksum: str
    direct_reduction_digest: str
    partitioned_reduction_digest: str
    direct_weights_digest: str
    partitioned_weights_digest: str
    direct_prediction_checksum: str
    partitioned_prediction_checksum: str
    all_equal: bool
    partition_accounts: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "record_count": self.record_count,
            "partitions": self.partitions,
            "direct_feature_checksum": self.direct_feature_checksum,
            "partitioned_feature_checksum": self.partitioned_feature_checksum,
            "direct_reduction_digest": self.direct_reduction_digest,
            "partitioned_reduction_digest": self.partitioned_reduction_digest,
            "direct_weights_digest": self.direct_weights_digest,
            "partitioned_weights_digest": self.partitioned_weights_digest,
            "direct_prediction_checksum": self.direct_prediction_checksum,
            "partitioned_prediction_checksum": self.partitioned_prediction_checksum,
            "all_equal": self.all_equal,
            "partition_accounts": [dict(account) for account in self.partition_accounts],
        }
