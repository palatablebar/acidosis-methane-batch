"""Micro-batch gradient staging, L2-clipped updates, and rollback wiping service."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from typing import Any, Iterable

from digester_methane_batch.biogas_yield_norm.contracts import NormalizedSlurryRecord
from digester_methane_batch.slurry_feed_slice.contracts import CanonicalFeedKey
from digester_methane_batch.tank_shard_reduce.service import pairwise_decimal_tree_sum

from .contracts import (
    GenerationFenceError,
    MethanogenStepConfig,
    MethanogenWeights,
    StepUpdateReceipt,
)


def _quant(value: Decimal, quantum: str) -> str:
    q = Decimal(quantum)
    rounded = value.quantize(q)
    if rounded == Decimal("0"):
        rounded = Decimal("0").quantize(q)
    return format(rounded, "f")


class MethanogenStepService:
    """Accumulates order-invariant per-sample gradients and fences model rollbacks."""

    def __init__(self, config: MethanogenStepConfig | None = None) -> None:
        self._config = config or MethanogenStepConfig()
        self._config.validate()
        self._active_generation = 0
        self._active_epoch = 1
        self._step_index = 0
        self._weights: tuple[Decimal, Decimal, Decimal, Decimal] = (Decimal("0"),) * 4
        self._bias: Decimal = self._config.initial_bias
        self._staged_grads: dict[CanonicalFeedKey, tuple[Decimal, ...]] = {}
        self._staged_sq_err: dict[CanonicalFeedKey, Decimal] = {}
        self._staged_tank_res: dict[CanonicalFeedKey, tuple[str, Decimal]] = {}

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def staged_count(self) -> int:
        return len(self._staged_grads)

    def _compute_digest(self, w_str: tuple[str, str, str, str], b_str: str, step_index: int) -> str:
        body = {"step_index": step_index, "weights": list(w_str), "bias": b_str}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()

    def current_weights(self) -> MethanogenWeights:
        q = self._config.output_quantize
        w = tuple(_quant(v, q) for v in self._weights)
        w4 = (w[0], w[1], w[2], w[3])
        b_str = _quant(self._bias, q)
        return MethanogenWeights(
            self._active_generation, self._active_epoch, self._step_index, w4, b_str,
            self._compute_digest(w4, b_str, self._step_index),
        )

    def _check_fence(self, generation: int, epoch: int) -> None:
        if epoch != self._active_epoch:
            raise GenerationFenceError(f"Epoch fence violation: received {epoch}, active {self._active_epoch}")
        if generation != self._active_generation:
            raise GenerationFenceError(f"Generation fence violation: received {generation}, active {self._active_generation}")

    def predict_one(self, rec: NormalizedSlurryRecord) -> Decimal:
        """Predict specific methane yield (m3 CH4 / kg VS) using active weights."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            terms = [self._weights[i] * rec.normalized_features[i] for i in range(4)] + [self._bias]
            return pairwise_decimal_tree_sum(terms, self._config.decimal_precision)

    def predict_batch(self, records: Iterable[NormalizedSlurryRecord]) -> dict[str, str]:
        """Return canonically ordered deterministic predictions keyed by record token."""
        q = self._config.output_quantize
        return {rec.key.as_token(): _quant(self.predict_one(rec), q) for rec in sorted(records, key=lambda r: r.key)}

    def stage_micro_batch(
        self, records: Iterable[NormalizedSlurryRecord], *, generation: int, epoch: int
    ) -> int:
        """Compute and stage exact per-sample gradients without mutating active weights."""
        self._check_fence(generation, epoch)
        added = 0
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for rec in records:
                residual = self.predict_one(rec) - rec.target_yield
                feats = rec.normalized_features
                self._staged_grads[rec.key] = (
                    residual * feats[0], residual * feats[1], residual * feats[2], residual * feats[3], residual,
                )
                self._staged_sq_err[rec.key] = residual * residual
                self._staged_tank_res[rec.key] = (rec.tank_address, residual)
                added += 1
        return added

    def commit_staged_step(
        self, *, expected_generation: int, target_generation: int, epoch: int
    ) -> StepUpdateReceipt:
        """Reduce staged gradients canonically, apply L2 clipping and decay step, and advance gen."""
        self._check_fence(expected_generation, epoch)
        ordered_keys = sorted(self._staged_grads)
        sample_count = len(ordered_keys)
        prec, q = self._config.decimal_precision, self._config.output_quantize
        if sample_count == 0:
            self._active_generation = target_generation
            z = _quant(Decimal("0"), q)
            return StepUpdateReceipt(
                target_generation, epoch, self._step_index, 0,
                _quant(self._config.base_learning_rate, q), z, False, z, self.current_weights(), {},
            )

        with localcontext() as ctx:
            ctx.prec = prec
            n_dec = Decimal(sample_count)
            grad_cols: list[list[Decimal]] = [[], [], [], [], []]
            sq_errs: list[Decimal] = []
            tank_res_buckets: dict[str, list[Decimal]] = {}
            for key in ordered_keys:
                gvec = self._staged_grads[key]
                for i in range(5):
                    grad_cols[i].append(gvec[i])
                sq_errs.append(self._staged_sq_err[key])
                t_addr, t_res = self._staged_tank_res[key]
                tank_res_buckets.setdefault(t_addr, []).append(t_res)

            mean_grads = [pairwise_decimal_tree_sum(grad_cols[i], prec) / n_dec for i in range(5)]
            for i in range(4):
                mean_grads[i] += self._config.l2_weight_decay * self._weights[i]

            sq_norm = pairwise_decimal_tree_sum([g * g for g in mean_grads], prec)
            raw_norm = sq_norm.sqrt() if sq_norm > Decimal("0") else Decimal("0")
            clipped = raw_norm > self._config.gradient_clip_norm
            if clipped:
                scale = self._config.gradient_clip_norm / raw_norm
                mean_grads = [g * scale for g in mean_grads]

            eff_lr = self._config.base_learning_rate * (self._config.decay_rate ** self._step_index)
            new_w = tuple(Decimal(_quant(self._weights[i] - eff_lr * mean_grads[i], q)) for i in range(4))
            new_b = Decimal(_quant(self._bias - eff_lr * mean_grads[4], q))
            mse = pairwise_decimal_tree_sum(sq_errs, prec) / n_dec
            tank_mean_res = {
                addr: round(float(pairwise_decimal_tree_sum(vals, prec) / Decimal(len(vals))), 6)
                for addr, vals in sorted(tank_res_buckets.items())
            }

        self._weights = (new_w[0], new_w[1], new_w[2], new_w[3])
        self._bias = new_b
        self._step_index += 1
        self._active_generation = target_generation
        self.clear_staged_buffer()
        return StepUpdateReceipt(
            target_generation, epoch, self._step_index, sample_count,
            _quant(eff_lr, q), _quant(raw_norm, q), clipped, _quant(mse, q), self.current_weights(), tank_mean_res,
        )

    def clear_staged_buffer(self) -> int:
        dropped = len(self._staged_grads)
        self._staged_grads.clear()
        self._staged_sq_err.clear()
        self._staged_tank_res.clear()
        return dropped

    def export_state(self) -> dict[str, Any]:
        return self.current_weights().to_dict()

    def rollback_to_snapshot(
        self, *, target_generation: int, new_epoch: int, weights_state: dict[str, Any]
    ) -> MethanogenWeights:
        """Atomically wipe staged buffers, restore checkpoint weights, and update epoch fence."""
        self.clear_staged_buffer()
        restored = MethanogenWeights.from_dict(
            weights_state, default_bias=_quant(self._config.initial_bias, self._config.output_quantize)
        )
        self._weights = tuple(Decimal(w) for w in restored.weights)  # type: ignore[assignment]
        self._bias = Decimal(restored.bias)
        self._step_index = restored.step_index
        self._active_generation = target_generation
        self._active_epoch = new_epoch
        return self.current_weights()
