"""Six-mode parity verifier, fault-replay orchestrator, and O(N) memory benchmark."""

from .contracts import (
    BatchSettlementParityReport,
    BenchmarkReport,
    FaultReplayCheck,
    FaultReplayReport,
    ModeParityOutcome,
    SixModeParityReport,
)
from .service import MethaneParityKitService, build_synthetic_digester_feed

__all__ = [
    "ModeParityOutcome",
    "SixModeParityReport",
    "BatchSettlementParityReport",
    "FaultReplayCheck",
    "FaultReplayReport",
    "BenchmarkReport",
    "MethaneParityKitService",
    "build_synthetic_digester_feed",
]
