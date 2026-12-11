"""Median-anchored offset-invariant scaling service with rollback state fencing."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from typing import Any, Iterable

from digester_methane_batch.slurry_feed_slice.contracts import FEATURE_NAMES, SlurryFeedRecord

from .contracts import (
    NormBatchOutput,
    NormCalibration,
    NormConfig,
    NormFenceError,
    NormalizedSlurryRecord,
)


def quantize_decimal_str(value: Decimal, quantum: str = "1e-12") -> str:
    """Format a Decimal canonically with fixed quantum and no negative zero."""
    q = Decimal(quantum)
    rounded = value.quantize(q)
    if rounded == Decimal("0"):
        rounded = Decimal("0").quantize(q)
    return format(rounded, "f")


def _pairwise_sum(values: list[Decimal], precision: int) -> Decimal:
    if not values:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = precision
        level = list(values)
        while len(level) > 1:
            level = [
                level[i] + level[i + 1] if i + 1 < len(level) else level[i]
                for i in range(0, len(level), 2)
            ]
        return level[0]


def _exact_median(sorted_vals: list[Decimal], precision: int) -> Decimal:
    count = len(sorted_vals)
    if count == 0:
        return Decimal("0")
    mid = count // 2
    if count % 2 == 1:
        return sorted_vals[mid]
    with localcontext() as ctx:
        ctx.prec = precision
        return (sorted_vals[mid - 1] + sorted_vals[mid]) / Decimal("2")


class BiogasYieldNormService:
    """Computes median-anchored shift-invariant feature scales and fences rollbacks."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._config.validate()
        self._active_generation = 0
        self._active_epoch = 1
        self._active_calibration = NormCalibration.from_dict({})
        self._history: dict[int, NormCalibration] = {0: self._active_calibration}

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def active_calibration(self) -> NormCalibration:
        return self._active_calibration

    def _to_dec(self, value: float | Decimal) -> Decimal:
        return value if isinstance(value, Decimal) else Decimal(str(value))

    def fit_calibration(
        self, records: Iterable[SlurryFeedRecord], *, generation: int, epoch: int
    ) -> NormCalibration:
        """Fit median-anchored robust scaling over canonically sorted slurry records."""
        if epoch < self._active_epoch:
            raise NormFenceError(f"Stale normalization epoch {epoch} < active epoch {self._active_epoch}")
        ordered = sorted(records, key=lambda r: r.canonical_key)
        count = len(ordered)
        if count == 0:
            body = {"generation": generation, "epoch": epoch, "sample_count": 0, "medians": ["0"] * 4, "scales": ["0"] * 4, "constant_mask": [True] * 4}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
            return NormCalibration(generation, epoch, 0, True, FEATURE_NAMES, ("0",) * 4, ("0",) * 4, (True,) * 4, digest)

        prec, q = self._config.decimal_precision, self._config.output_quantize
        medians_out: list[str] = []
        scales_out: list[str] = []
        const_mask: list[bool] = []
        with localcontext() as ctx:
            ctx.prec = prec
            for col in range(len(FEATURE_NAMES)):
                col_vals = [self._to_dec(r.feature_tuple()[col]) for r in ordered]
                med = _exact_median(sorted(col_vals), prec)
                # Shift by exact median before squaring to prevent high-offset cancellation
                sq_devs = [(v - med) * (v - med) for v in col_vals]
                mean_sq = _pairwise_sum(sq_devs, prec) / Decimal(count)
                rms_scale = mean_sq.sqrt() if mean_sq > Decimal("0") else Decimal("0")
                if rms_scale < self._config.min_scale_floor:
                    const_mask.append(True)
                    scales_out.append("0")
                else:
                    const_mask.append(False)
                    scales_out.append(quantize_decimal_str(rms_scale, q))
                medians_out.append(quantize_decimal_str(med, q))

        digest_body = {"sample_count": count, "medians": medians_out, "scales": scales_out, "constant_mask": const_mask}
        digest = hashlib.sha256(json.dumps(digest_body, sort_keys=True).encode("utf-8")).hexdigest()
        return NormCalibration(
            generation, epoch, count, False, FEATURE_NAMES, tuple(medians_out), tuple(scales_out), tuple(const_mask), digest
        )

    def transform_records(
        self, records: Iterable[SlurryFeedRecord], calibration: NormCalibration
    ) -> NormBatchOutput:
        """Transform records into canonical normalized Decimal vectors."""
        ordered = sorted(records, key=lambda r: r.canonical_key)
        prec, q = self._config.decimal_precision, self._config.output_quantize
        med_dec = [Decimal(m) for m in calibration.medians]
        scale_dec = [Decimal(s) for s in calibration.scales]
        normalized: list[NormalizedSlurryRecord] = []
        hasher = hashlib.sha256()

        with localcontext() as ctx:
            ctx.prec = prec
            for rec in ordered:
                raw_feats = rec.feature_tuple()
                cols = [
                    Decimal("0")
                    if calibration.is_empty or calibration.constant_mask[i]
                    else Decimal(quantize_decimal_str((self._to_dec(raw_feats[i]) - med_dec[i]) / scale_dec[i], q))
                    for i in range(4)
                ]
                target_dec = Decimal(quantize_decimal_str(self._to_dec(rec.methane_yield_m3_per_kg_vs), q))
                norm_rec = NormalizedSlurryRecord(
                    rec.canonical_key, rec.tank_address, rec.event_ts_s,
                    (cols[0], cols[1], cols[2], cols[3]), target_dec, rec.vfa_alk_ratio, rec.tank_temp_c,
                )
                normalized.append(norm_rec)
                line = f"{rec.canonical_key.as_token()}|" + ",".join(str(v) for v in norm_rec.normalized_features) + f"|{target_dec}"
                hasher.update(line.encode("utf-8"))
        return NormBatchOutput(calibration, tuple(normalized), hasher.hexdigest())

    def fit_and_transform(
        self, records: Iterable[SlurryFeedRecord], *, generation: int, epoch: int, commit_state: bool = True
    ) -> NormBatchOutput:
        """Fit calibration on the canonical record set and transform records."""
        materialized = list(records)
        cal = self.fit_calibration(materialized, generation=generation, epoch=epoch)
        output = self.transform_records(materialized, cal)
        if commit_state:
            self._active_generation = generation
            self._active_epoch = epoch
            self._active_calibration = cal
            self._history[generation] = cal
        return output

    def export_state(self) -> dict[str, Any]:
        return self._active_calibration.to_dict()

    def reset_to_snapshot(
        self, *, target_generation: int, new_epoch: int, norm_state: dict[str, Any]
    ) -> NormCalibration:
        """Atomically restore calibration state on rollback and purge discarded generations."""
        restored = NormCalibration.from_dict(norm_state)
        self._active_generation = target_generation
        self._active_epoch = new_epoch
        self._active_calibration = restored
        self._history = {g: c for g, c in self._history.items() if g <= target_generation}
        self._history[target_generation] = restored
        return restored
