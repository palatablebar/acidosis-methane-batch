"""Anaerobic digester slurry feed telemetry intake and canonical sharding."""

from .contracts import (
    FEATURE_NAMES,
    CanonicalFeedKey,
    SlurryFeedRecord,
    SlurrySliceBundle,
    SlurrySlicePolicy,
    SlurrySliceStats,
)
from .service import (
    SlurryFeedSliceService,
    assign_canonical_shard,
    parse_slurry_record,
)

__all__ = [
    "FEATURE_NAMES",
    "CanonicalFeedKey",
    "SlurryFeedRecord",
    "SlurrySliceBundle",
    "SlurrySlicePolicy",
    "SlurrySliceStats",
    "SlurryFeedSliceService",
    "assign_canonical_shard",
    "parse_slurry_record",
]
