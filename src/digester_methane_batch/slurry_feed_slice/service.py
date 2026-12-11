"""Causal filtering, sentinel/padding isolation, and canonical sharding service."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable, Mapping

from .contracts import (
    CanonicalFeedKey,
    SlurryFeedRecord,
    SlurrySliceBundle,
    SlurrySlicePolicy,
    SlurrySliceStats,
)


def assign_canonical_shard(key: CanonicalFeedKey, shard_count: int) -> int:
    """Deterministically assign a shard index from the canonical key."""
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    digest = hashlib.sha256(key.as_token().encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % shard_count
    return bucket


def parse_slurry_record(raw: SlurryFeedRecord | Mapping[str, Any]) -> SlurryFeedRecord:
    """Convert raw mapping or record into a strongly typed SlurryFeedRecord."""
    if isinstance(raw, SlurryFeedRecord):
        return raw
    bay = str(raw["digester_bay"]).strip()
    tank = str(raw["tank_id"]).strip()
    if not bay or not tank:
        raise ValueError("digester_bay and tank_id must be non-empty")
    return SlurryFeedRecord(
        digester_bay=bay,
        tank_id=tank,
        feed_seq=int(raw["feed_seq"]),
        event_ts_s=float(raw["event_ts_s"]),
        volatile_solids_pct=float(raw["volatile_solids_pct"]),
        cn_ratio=float(raw["cn_ratio"]),
        tank_temp_c=float(raw["tank_temp_c"]),
        vfa_alk_ratio=float(raw["vfa_alk_ratio"]),
        methane_yield_m3_per_kg_vs=float(raw["methane_yield_m3_per_kg_vs"]),
        is_flush_padding=bool(raw.get("is_flush_padding", False)),
        batch_tag=str(raw.get("batch_tag", "")),
    )


class SlurryFeedSliceService:
    """Validates, filters, deduplicates, and shards digester slurry telemetry."""

    def __init__(self, default_policy: SlurrySlicePolicy | None = None) -> None:
        self._default_policy = default_policy or SlurrySlicePolicy()
        self._default_policy.validate()

    @property
    def default_policy(self) -> SlurrySlicePolicy:
        return self._default_policy

    def _has_nonfinite(self, rec: SlurryFeedRecord) -> bool:
        numeric_fields = (
            rec.event_ts_s,
            rec.volatile_solids_pct,
            rec.cn_ratio,
            rec.tank_temp_c,
            rec.vfa_alk_ratio,
            rec.methane_yield_m3_per_kg_vs,
        )
        return any(not math.isfinite(val) for val in numeric_fields)

    def _has_sentinel(
        self, rec: SlurryFeedRecord, sentinels: tuple[float, ...]
    ) -> bool:
        if not sentinels:
            return False
        values = (
            rec.volatile_solids_pct,
            rec.cn_ratio,
            rec.tank_temp_c,
            rec.vfa_alk_ratio,
            rec.methane_yield_m3_per_kg_vs,
        )
        for val in values:
            for sentinel in sentinels:
                if math.isclose(val, sentinel, rel_tol=0.0, abs_tol=1e-9):
                    return True
        return False

    def slice_records(
        self,
        raw_records: Iterable[SlurryFeedRecord | Mapping[str, Any]],
        policy: SlurrySlicePolicy | None = None,
    ) -> SlurrySliceBundle:
        """Apply causal cutoff, sentinel/padding isolation, deduplication, and sharding."""
        active = policy or self._default_policy
        active.validate()

        parsed: list[SlurryFeedRecord] = [parse_slurry_record(item) for item in raw_records]
        total_received = len(parsed)

        dropped_padding = 0
        dropped_nonfinite = 0
        dropped_sentinel = 0
        dropped_future = 0
        dropped_expired = 0
        dropped_duplicate = 0
        dropped_invalid_yield = 0
        rejected_keys: list[str] = []

        # Pre-sort by canonical key and event timestamp so duplicate resolution is order-invariant
        candidates: list[SlurryFeedRecord] = []
        for rec in parsed:
            token = rec.canonical_key.as_token()
            if rec.is_flush_padding:
                dropped_padding += 1
                rejected_keys.append(f"padding:{token}")
                continue
            if self._has_nonfinite(rec):
                dropped_nonfinite += 1
                rejected_keys.append(f"nonfinite:{token}")
                continue
            if self._has_sentinel(rec, active.sentinel_values):
                dropped_sentinel += 1
                rejected_keys.append(f"sentinel:{token}")
                continue
            if (
                active.causal_cutoff_ts_s is not None
                and rec.event_ts_s > active.causal_cutoff_ts_s
            ):
                dropped_future += 1
                rejected_keys.append(f"future:{token}")
                continue
            if (
                active.min_retention_ts_s is not None
                and rec.event_ts_s < active.min_retention_ts_s
            ):
                dropped_expired += 1
                rejected_keys.append(f"expired:{token}")
                continue
            if (
                not active.allow_negative_yield
                and rec.methane_yield_m3_per_kg_vs < 0.0
            ):
                dropped_invalid_yield += 1
                rejected_keys.append(f"neg_yield:{token}")
                continue
            candidates.append(rec)

        candidates.sort(
            key=lambda r: (
                r.digester_bay,
                r.tank_id,
                r.feed_seq,
                r.event_ts_s,
                r.methane_yield_m3_per_kg_vs,
            )
        )

        seen_keys: set[CanonicalFeedKey] = set()
        valid_records: list[SlurryFeedRecord] = []
        for rec in candidates:
            key = rec.canonical_key
            if key in seen_keys:
                dropped_duplicate += 1
                rejected_keys.append(f"duplicate:{key.as_token()}")
                continue
            seen_keys.add(key)
            valid_records.append(rec)

        shards_mut: dict[int, list[SlurryFeedRecord]] = {
            idx: [] for idx in range(active.shard_count)
        }
        for rec in valid_records:
            shard_id = assign_canonical_shard(rec.canonical_key, active.shard_count)
            shards_mut[shard_id].append(rec)

        shards_frozen: dict[int, tuple[SlurryFeedRecord, ...]] = {
            idx: tuple(rows) for idx, rows in shards_mut.items()
        }

        stats = SlurrySliceStats(
            total_received=total_received,
            valid_count=len(valid_records),
            dropped_padding=dropped_padding,
            dropped_nonfinite=dropped_nonfinite,
            dropped_sentinel=dropped_sentinel,
            dropped_future=dropped_future,
            dropped_expired=dropped_expired,
            dropped_duplicate=dropped_duplicate,
            dropped_invalid_yield=dropped_invalid_yield,
        )
        rejected_keys.sort()
        return SlurrySliceBundle(
            valid_records=tuple(valid_records),
            shards=shards_frozen,
            stats=stats,
            causal_cutoff_ts_s=active.causal_cutoff_ts_s,
            shard_count=active.shard_count,
            rejected_keys=tuple(rejected_keys),
        )

    def partition_micro_batches(
        self,
        records: Iterable[SlurryFeedRecord],
        batch_size: int,
    ) -> tuple[tuple[SlurryFeedRecord, ...], ...]:
        """Split a sequence of records into fixed-size micro-batches without altering order."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        items = list(records)
        if not items:
            return ()
        return tuple(
            tuple(items[idx : idx + batch_size])
            for idx in range(0, len(items), batch_size)
        )

    def merge_slice_bundles(
        self,
        bundles: Iterable[SlurrySliceBundle],
        policy: SlurrySlicePolicy | None = None,
    ) -> SlurrySliceBundle:
        """Deterministically merge multiple independently sliced bundles."""
        combined: list[SlurryFeedRecord] = []
        for bundle in bundles:
            combined.extend(bundle.valid_records)
        return self.slice_records(combined, policy=policy)
