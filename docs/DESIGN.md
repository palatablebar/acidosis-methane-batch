# Design Document: digester_methane_batch

## 1. Operational Context

Food-waste anaerobic digestion plants operate multiple parallel bays and cylindrical digester tanks receiving heterogeneous organic slurry micro-batches. Predicting specific methane yield (`m3 CH4 / kg VS`) reliably across varying batching schedules, sensor calibration offsets, late tank retractions, and checkpoint rollbacks requires deterministic numerical reduction and atomic cross-module state fencing.

## 2. Subsystem Dependency Graph

All seven subpackages live under `src/digester_methane_batch/` with strictly acyclic cross-package imports limited to `__init__.py`, `contracts.py`, and `service.py`:

```text
slurry_feed_slice (Level 0)       digester_ckpt_db (Level 0)
        |
        +---> biogas_yield_norm (Level 1)
        |             |
        +-------------+---> tank_shard_reduce (Level 1)
                                   |
                                   +---> methanogen_step (Level 2)
                                   |            |
                                   +------------+---> acidosis_drift_gate (Level 2)
                                                               |
                                                      methane_parity_kit (Level 3)
```

`pipeline.py` composes all seven services behind a thread-safe re-entrant lock (`threading.RLock`), ensuring that in-memory state transitions and SQLite WAL commits succeed or revert atomically.

## 3. Numerical Determinism & Isolation

### 3.1 Causal Intake & Masking
`slurry_feed_slice` validates every incoming telemetry row before it enters scaling or reduction:
- Flush-line purge and padded tensor slots (`is_flush_padding=True`) are excluded before any statistic is computed.
- Non-finite floating-point readings (`NaN`, `+Inf`, `-Inf`), configured sensor sentinel codes (`-999.0`, `-9999.0`, `99999.0`), and invalid negative yields are dropped and tallied.
- Causal retention cutoffs (`event_ts_s <= causal_cutoff_ts_s`) strictly prevent future retention-window telemetry from leaking into training or scoring slices.
- Canonical sorting by `(digester_bay, tank_id, feed_seq)` with deterministic SHA-256 shard assignment ensures identical ordering regardless of arrival permutation.

### 3.2 Offset-Invariant Scaling
`biogas_yield_norm` anchors each telemetry column at its exact sorted `Decimal(prec=32)` median and subtracts that median prior to squaring deviations. High DC sensor offsets (for example `+1e6` added to temperature or volatile solids telemetry) cancel before second-moment accumulation. Constant columns (`scale < min_scale_floor`) map cleanly to zero without division errors, and empty batches return an explicit `is_empty=True` calibration snapshot.

### 3.3 Balanced Pairwise Tree Reduction & Late Retraction
`tank_shard_reduce` flattens shard or micro-batch inputs, sorts by canonical key, and reduces feature sums, squared sums, target sums, and feature-target cross-products through a balanced pairwise binary tree in `Decimal(prec=32)` quantized to `1e-24`. Each tank retains an exact `TankShardSummary` so late retractions subtract exact tank sufficient statistics and yield the identical digest as reducing the dataset with that tank omitted.

### 3.4 Staged Micro-Batch Regression & Acidosis Gating
`methanogen_step` stages exact per-sample gradients keyed by `CanonicalFeedKey` without mutating active weights until commit time. At commit, staged gradients are canonically ordered, tree-reduced, regularized with L2 weight decay, clipped by L2 norm, and applied with an exponential-decay learning rate. `acidosis_drift_gate` evaluates per-tank VFA/alkalinity risk using max-shifted exponential normalization (safe for extreme positive or negative risk scores), quarantines acidifying or robust-outlier tanks, and tracks cross-batch VFA drift.

## 4. Transactional Persistence & Rollback Fencing

`digester_ckpt_db` manages three primary tables (`digester_generations`, `slurry_commits`, `retracted_tanks`) plus `digester_meta` in SQLite WAL mode (`PRAGMA journal_mode=WAL`, `BEGIN IMMEDIATE`):
- **Optimistic generation concurrency**: commits assert `head_generation == expected_generation`.
- **Idempotent replay vs conflict**: re-submitting a `batch_key` with an identical `payload_hash` returns the original commit receipt; re-submitting with a different `payload_hash` raises `BatchKeyConflictError`.
- **Atomic multi-module rollback**: `rollback_to_generation(target)` marks later generations and commits `rolled_back`, increments `active_epoch`, and returns the target `GenerationSnapshot`. `DigesterMethanePipeline` atomically resets `biogas_yield_norm`, wipes staged buffers and restores weights in `methanogen_step`, and restores the VFA baseline in `acidosis_drift_gate`. Any delayed write carrying a prior generation or epoch fails its fence check.

## 5. Phase-2 Extension Hooks

The current release deliberately scopes execution to single-plant synchronous batch commits. Three clean extension seams are reserved for Phase-2:
1. **Federated Multi-Plant Snapshot Sync**: `GenerationSnapshot.to_dict()` and deterministic `reduction_digest` values provide an immutable wire format for future asynchronous replication across regional biogas facilities.
2. **Seasonal Thermophilic/Mesophilic Regime Profiles**: `NormConfig` and `AcidosisDriftConfig` accept pluggable temperature anchors (`optimal_temp_c`) without changing reduction or ledger schemas.
3. **Continuous SCADA Frame Bridge**: `SlurryFeedSliceService.merge_slice_bundles` provides the boundary for a future streaming PLC/MQTT adapter to fold rolling time-window micro-frames into causal slices.
