"""Data contracts and exceptions for the SQLite WAL digester checkpoint ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class LedgerError(RuntimeError):
    """Base error raised by the digester checkpoint ledger."""


class OptimisticConflictError(LedgerError):
    """Raised when a commit targets a stale expected generation."""


class BatchKeyConflictError(LedgerError):
    """Raised when an existing batch_key is re-submitted with a different payload hash."""


class UnknownGenerationError(LedgerError):
    """Raised when requesting or rolling back to a non-existent generation."""


@dataclass(frozen=True)
class GenerationSnapshot:
    """Persisted checkpoint snapshot for a committed digester generation."""

    generation: int
    parent_generation: int | None
    epoch: int
    status: str
    weights_state: dict[str, Any]
    norm_state: dict[str, Any]
    drift_state: dict[str, Any]
    reduction_digest: str
    created_at_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommitReceipt:
    """Result of an idempotent, generation-checked slurry batch commit."""

    commit_id: int
    batch_key: str
    payload_hash: str
    generation: int
    epoch: int
    record_count: int
    idempotent_replay: bool
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionEntry:
    """Audit record for a late tank retraction applied against a generation."""

    retraction_id: int
    generation: int
    digester_bay: str
    tank_id: str
    reason: str
    delta_payload: dict[str, Any]
    created_at_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling the ledger back to an earlier committed generation."""

    target_generation: int
    previous_generation: int
    new_epoch: int
    rolled_back_generations: tuple[int, ...]
    restored_snapshot: GenerationSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_generation": self.target_generation,
            "previous_generation": self.previous_generation,
            "new_epoch": self.new_epoch,
            "rolled_back_generations": list(self.rolled_back_generations),
            "restored_snapshot": self.restored_snapshot.to_dict(),
        }
