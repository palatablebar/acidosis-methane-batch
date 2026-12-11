"""Batch-invariant anaerobic digester slurry reduction and methane yield pipeline."""

from .pipeline import (
    DigesterMethanePipeline,
    DigesterPipelineConfig,
    load_default_config,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DigesterPipelineConfig",
    "DigesterMethanePipeline",
    "load_default_config",
]
