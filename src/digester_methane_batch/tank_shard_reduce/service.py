"""Balanced pairwise Decimal(prec=32) tree reduction and exact retraction service."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from typing import Iterable, Mapping, Sequence

from digester_methane_batch.biogas_yield_norm.contracts import NormalizedSlurryRecord

from .contracts import (
    ReductionEnvelope,
    ReductionRetractionError,
    RetractionDelta,
    TankShardSummary,
    TreeReduceConfig,
)


def _fmt_dec(value: Decimal, quantum: str) -> str:
    q = Decimal(quantum)
    rounded = value.quantize(q)
    if rounded == Decimal("0"):
        rounded = Decimal("0").quantize(q)
    return format(rounded, "f")


def pairwise_decimal_tree_sum(values: Sequence[Decimal], precision: int = 32) -> Decimal:
    """Reduce a sequence of Decimals with a balanced pairwise binary tree."""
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


class TankShardReduceService:
    """Executes canonical pairwise tree reduction across shards and supports tank retractions."""

    def __init__(self, config: TreeReduceConfig | None = None) -> None:
        self._config = config or TreeReduceConfig()
        self._config.validate()

    @property
    def config(self) -> TreeReduceConfig:
        return self._config

    def _compute_digest(
        self,
        record_count: int,
        feature_sums: tuple[str, str, str, str],
        feature_sq_sums: tuple[str, str, str, str],
        target_sum: str,
        target_sq_sum: str,
        cross_feature_target: tuple[str, str, str, str],
        tank_addresses: Sequence[str],
    ) -> str:
        payload = {
            "record_count": record_count,
            "feature_sums": list(feature_sums),
            "feature_sq_sums": list(feature_sq_sums),
            "target_sum": target_sum,
            "target_sq_sum": target_sq_sum,
            "cross_feature_target": list(cross_feature_target),
            "tank_addresses": sorted(tank_addresses),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _reduce_group(self, ordered: Sequence[NormalizedSlurryRecord]) -> tuple[Any, ...]:
        prec, q = self._config.decimal_precision, self._config.output_quantize
        if not ordered:
            z = _fmt_dec(Decimal("0"), q)
            return (z, z, z, z), (z, z, z, z), z, z, (z, z, z, z), z, z

        with localcontext() as ctx:
            ctx.prec = prec
            f_cols: list[list[Decimal]] = [[], [], [], []]
            fsq_cols: list[list[Decimal]] = [[], [], [], []]
            c_cols: list[list[Decimal]] = [[], [], [], []]
            targets, t_sqs, vfas, temps = [], [], [], []
            for rec in ordered:
                y = rec.target_yield
                targets.append(y)
                t_sqs.append(y * y)
                vfas.append(Decimal(str(rec.raw_vfa_alk_ratio)))
                temps.append(Decimal(str(rec.raw_tank_temp_c)))
                for c in range(4):
                    x = rec.normalized_features[c]
                    f_cols[c].append(x)
                    fsq_cols[c].append(x * x)
                    c_cols[c].append(x * y)
            f_sums = tuple(_fmt_dec(pairwise_decimal_tree_sum(f_cols[c], prec), q) for c in range(4))
            f_sq = tuple(_fmt_dec(pairwise_decimal_tree_sum(fsq_cols[c], prec), q) for c in range(4))
            cross = tuple(_fmt_dec(pairwise_decimal_tree_sum(c_cols[c], prec), q) for c in range(4))
            return (
                (f_sums[0], f_sums[1], f_sums[2], f_sums[3]),
                (f_sq[0], f_sq[1], f_sq[2], f_sq[3]),
                _fmt_dec(pairwise_decimal_tree_sum(targets, prec), q),
                _fmt_dec(pairwise_decimal_tree_sum(t_sqs, prec), q),
                (cross[0], cross[1], cross[2], cross[3]),
                _fmt_dec(pairwise_decimal_tree_sum(vfas, prec), q),
                _fmt_dec(pairwise_decimal_tree_sum(temps, prec), q),
            )

    def reduce_records(self, records: Iterable[NormalizedSlurryRecord]) -> ReductionEnvelope:
        """Canonically sort records and execute balanced pairwise tree reduction."""
        ordered = sorted(records, key=lambda r: r.key)
        f_sums, f_sq, t_sum, t_sq, cross, _, _ = self._reduce_group(ordered)
        by_tank: dict[str, list[NormalizedSlurryRecord]] = {}
        for rec in ordered:
            by_tank.setdefault(rec.tank_address, []).append(rec)

        tank_summaries: dict[str, TankShardSummary] = {}
        for addr in sorted(by_tank):
            rows = by_tank[addr]
            tf, tfsq, ty, tysq, tc, tvfa, ttemp = self._reduce_group(rows)
            first = rows[0]
            tank_summaries[addr] = TankShardSummary(
                first.key.digester_bay, first.key.tank_id, len(rows), tf, tfsq, ty, tysq, tc, tvfa, ttemp
            )

        digest = self._compute_digest(len(ordered), f_sums, f_sq, t_sum, t_sq, cross, list(tank_summaries))
        return ReductionEnvelope(len(ordered), f_sums, f_sq, t_sum, t_sq, cross, tank_summaries, digest)

    def reduce_sharded_batches(
        self,
        sharded_records: Mapping[int, Sequence[NormalizedSlurryRecord]] | Sequence[Sequence[NormalizedSlurryRecord]],
    ) -> ReductionEnvelope:
        """Flatten sharded or micro-batched collections and reduce canonically."""
        flattened: list[NormalizedSlurryRecord] = []
        if isinstance(sharded_records, Mapping):
            for sid in sorted(sharded_records):
                flattened.extend(sharded_records[sid])
        else:
            for chunk in sharded_records:
                flattened.extend(chunk)
        return self.reduce_records(flattened)

    def apply_retraction_delta(
        self, envelope: ReductionEnvelope, *, digester_bay: str, tank_id: str
    ) -> RetractionDelta:
        """Subtract a late-retracted tank's exact summary from an existing envelope."""
        target_addr = f"{digester_bay}/{tank_id}"
        if target_addr not in envelope.tank_summaries:
            raise ReductionRetractionError(f"Tank '{target_addr}' is not present in the reduction envelope")
        retracted = envelope.tank_summaries[target_addr]
        prec, q = self._config.decimal_precision, self._config.output_quantize

        with localcontext() as ctx:
            ctx.prec = prec
            new_count = envelope.record_count - retracted.record_count
            new_f = tuple(_fmt_dec(Decimal(envelope.feature_sums[i]) - Decimal(retracted.feature_sums[i]), q) for i in range(4))
            new_fsq = tuple(_fmt_dec(Decimal(envelope.feature_sq_sums[i]) - Decimal(retracted.feature_sq_sums[i]), q) for i in range(4))
            new_cross = tuple(_fmt_dec(Decimal(envelope.cross_feature_target[i]) - Decimal(retracted.cross_feature_target[i]), q) for i in range(4))
            new_t = _fmt_dec(Decimal(envelope.target_sum) - Decimal(retracted.target_sum), q)
            new_tsq = _fmt_dec(Decimal(envelope.target_sq_sum) - Decimal(retracted.target_sq_sum), q)

        remaining = {k: v for k, v in envelope.tank_summaries.items() if k != target_addr}
        nf4 = (new_f[0], new_f[1], new_f[2], new_f[3])
        nfsq4 = (new_fsq[0], new_fsq[1], new_fsq[2], new_fsq[3])
        nc4 = (new_cross[0], new_cross[1], new_cross[2], new_cross[3])
        updated_digest = self._compute_digest(new_count, nf4, nfsq4, new_t, new_tsq, nc4, list(remaining))
        updated_env = ReductionEnvelope(new_count, nf4, nfsq4, new_t, new_tsq, nc4, remaining, updated_digest)
        return RetractionDelta(digester_bay, tank_id, retracted.record_count, envelope.reduction_digest, updated_digest, updated_env)
