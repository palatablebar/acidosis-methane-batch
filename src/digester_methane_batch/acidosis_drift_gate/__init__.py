"""Cross-batch VFA acidosis drift detector, safe tank weighting, and quarantine gate."""

from .contracts import (
    AcidosisDriftConfig,
    AcidosisFenceError,
    AcidosisGateSnapshot,
    AcidosisGateVerdict,
    TankHealthAssessment,
)
from .service import AcidosisDriftGateService, compute_max_shifted_weights

__all__ = [
    "AcidosisFenceError",
    "AcidosisDriftConfig",
    "TankHealthAssessment",
    "AcidosisGateSnapshot",
    "AcidosisGateVerdict",
    "AcidosisDriftGateService",
    "compute_max_shifted_weights",
]
