"""Batch-invariant anaerobic digester slurry reduction and methane yield pipeline."""

from .adjudication import (
    AdjudicationReport,
    AdjudicationCheck,
    run_adjudication,
    render_markdown,
)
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
    "AdjudicationReport",
    "AdjudicationCheck",
    "run_adjudication",
    "render_markdown",
]
