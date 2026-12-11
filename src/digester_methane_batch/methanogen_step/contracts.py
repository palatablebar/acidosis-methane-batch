"""Data contracts for exponential-decay L2-clipped methane yield regression."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class GenerationFenceError(RuntimeError):
    """Raised when a staged gradient or optimizer step violates generation/epoch fencing."""


@dataclass(frozen=True)
class MethanogenStepConfig:
    """Hyperparameters for exponential-decay L2-clipped micro-batch regression."""

    base_learning_rate: Decimal = Decimal("0.08")
    decay_rate: Decimal = Decimal("0.92")
    l2_weight_decay: Decimal = Decimal("0.005")
    gradient_clip_norm: Decimal = Decimal("2.5")
    decimal_precision: int = 32
    output_quantize: str = "1e-18"
    initial_bias: Decimal = Decimal("0.32")

    def validate(self) -> None:
        if self.base_learning_rate <= Decimal("0"):
            raise ValueError("base_learning_rate must be positive")
        if not (Decimal("0") < self.decay_rate <= Decimal("1")):
            raise ValueError("decay_rate must lie in (0, 1]")
        if self.l2_weight_decay < Decimal("0"):
            raise ValueError("l2_weight_decay must be non-negative")
        if self.gradient_clip_norm <= Decimal("0"):
            raise ValueError("gradient_clip_norm must be positive")
        if self.decimal_precision < 16:
            raise ValueError("decimal_precision must be >= 16")


@dataclass(frozen=True)
class MethanogenWeights:
    """Versioned methane-yield linear regression parameters."""

    generation: int
    epoch: int
    step_index: int
    weights: tuple[str, str, str, str]
    bias: str
    weights_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "epoch": self.epoch,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "bias": self.bias,
            "weights_digest": self.weights_digest,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        default_bias: str = "0.320000000000000000",
    ) -> MethanogenWeights:
        if not data:
            zero = "0.000000000000000000"
            return cls(
                generation=0,
                epoch=1,
                step_index=0,
                weights=(zero, zero, zero, zero),
                bias=default_bias,
                weights_digest="genesis-weights",
            )
        w_list = [str(x) for x in data["weights"]]
        return cls(
            generation=int(data["generation"]),
            epoch=int(data["epoch"]),
            step_index=int(data["step_index"]),
            weights=(w_list[0], w_list[1], w_list[2], w_list[3]),
            bias=str(data["bias"]),
            weights_digest=str(data["weights_digest"]),
        )


@dataclass(frozen=True)
class StepUpdateReceipt:
    """Audit summary emitted after committing a staged micro-batch gradient step."""

    generation: int
    epoch: int
    step_index: int
    sample_count: int
    effective_lr: str
    raw_grad_norm: str
    clipped: bool
    mean_squared_error: str
    weights: MethanogenWeights
    tank_mean_residuals: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "epoch": self.epoch,
            "step_index": self.step_index,
            "sample_count": self.sample_count,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped": self.clipped,
            "mean_squared_error": self.mean_squared_error,
            "weights": self.weights.to_dict(),
            "tank_mean_residuals": self.tank_mean_residuals,
        }
