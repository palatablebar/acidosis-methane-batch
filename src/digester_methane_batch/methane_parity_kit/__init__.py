"""Six-mode parity verifier, fault-replay orchestrator, and O(N) memory benchmark."""

from .contracts import (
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
    "FaultReplayCheck",
    "FaultReplayReport",
    "BenchmarkReport",
    "MethaneParityKitService",
    "build_synthetic_digester_feed",
]
