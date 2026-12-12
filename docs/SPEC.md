# Technical Specification: digester_methane_batch

## 1. Runtime & Dependency Constraints

- Language: Python 3.11+ standard library only (`sqlite3`, `decimal`, `hashlib`, `http.server`, `argparse`, `unittest`, `tracemalloc`, `dataclasses`, `json`, `math`, `threading`, `random`, `pathlib`, `tempfile`).
- Third-party runtime dependencies: none (`pyproject.toml` declares `dependencies = []`).
- Default HTTP bind port: `8000` inside the service (`18586` host mapping when deployed via compose).

## 2. Core Data Contracts

### 2.1 SlurryFeedRecord
| Field | Type | Description |
| --- | --- | --- |
| `digester_bay` | `str` | Plant bay identifier (e.g., `bay-east`) |
| `tank_id` | `str` | Digester tank identifier (e.g., `tank-01`) |
| `feed_seq` | `int` | Monotonic slurry feed sequence number |
| `event_ts_s` | `float` | Telemetry event timestamp in epoch seconds |
| `volatile_solids_pct` | `float` | Feed volatile solids percentage |
| `cn_ratio` | `float` | Feed carbon-to-nitrogen ratio |
| `tank_temp_c` | `float` | Digester tank temperature in degrees Celsius |
| `vfa_alk_ratio` | `float` | Volatile fatty acids to alkalinity ratio |
| `methane_yield_m3_per_kg_vs` | `float` | Measured specific methane yield |
| `is_flush_padding` | `bool` | Flush-line purge or padded slot indicator |

### 2.2 Precision & Invariance Guarantees
- Feature scaling (`1e-12`) and tree reduction (`1e-24`) execute inside `Decimal` local contexts with `prec=32` so quadratic sums and tank retraction deltas remain lossless.
- Execution across `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes must yield identical `feature_checksum`, `reduction_digest`, `weights_digest`, and `prediction_checksum`.
- Late-tank retraction deltas must yield the identical `reduction_digest` as recomputing the reduction on the dataset excluding the retracted tank.

### 2.3 Acidosis Routing, Rollback Generation Alignment, and Window Settlement
- `POST /api/v1/digesters/commit` (and `DigesterMethanePipeline.commit_batch`) must evaluate the acidosis gate before the formal weight step: tanks in the verdict `quarantined_tanks` are excluded from the formal calibration fit and gradient update, while remaining in the complete audit envelope consumed by the drift gate, ledger `reduction_digest`, and the retraction channel. The routed formal `weights_digest` must equal a direct settlement over the same records with the quarantined tanks removed. The response carries `settlement_routing.mode` in `nominal | quarantined_continue | thin_sample_hold | all_quarantined_hold | routing_disabled`; hold modes freeze weights and still advance the ledger generation fence.
- The prospective generation used to label norm/step/drift state must equal the ledger's `MAX(generation)+1` allocation (`DigesterCkptDbService.next_generation()`), including after a rollback whose later rows are retained as `rolled_back`; a commit following rollback must not trip the generation fence.
- `settle_batch_window` must fit one global calibration over the merged window and commit one canonical step regardless of the input partition count, yielding identical feature/reduction/weights/prediction digests to a direct `commit_batch` over the union under constant operating conditions (including large constant temperature offsets and constant C/N columns).

## 3. SQLite WAL Ledger Schema

- `digester_meta(meta_key PRIMARY KEY, meta_val)` tracks `head_generation` and monotonic `active_epoch`.
- `digester_generations(generation PRIMARY KEY, parent_generation, epoch, status, weights_json, norm_state_json, drift_state_json, reduction_digest, created_at_s)` stores immutable generation checkpoints.
- `slurry_commits(commit_id PRIMARY KEY, batch_key UNIQUE, payload_hash, generation, epoch, record_count, reduction_json, status, created_at_s)` enforces batch idempotency and conflict detection.
- `retracted_tanks(retraction_id PRIMARY KEY, generation, digester_bay, tank_id, reason, delta_json, created_at_s)` records audited late-tank retractions.

## 4. HTTP Interface Specification

| Method | Path | Success | Error Codes |
| --- | --- | --- | --- |
| `GET` | `/healthz` | `200` | — |
| `GET` | `/routes` | `200` | — |
| `GET` | `/api/v1/digesters/state` | `200` | — |
| `POST` | `/api/v1/digesters/commit` | `200` | `400`, `409` |
| `POST` | `/api/v1/digesters/rollback` | `200` | `400`, `404`, `409` |
| `POST` | `/api/v1/digesters/retract` | `200` | `400`, `404` |
| `POST` | `/api/v1/digesters/parity` | `200` | `400` |

## 5. CLI Interface Specification

- `python3 -m digester_methane_batch demo [--db-path PATH] [--count N] [--seed S]`
- `python3 -m digester_methane_batch bench [--items N] [--batches B]`
- `python3 -m digester_methane_batch fault-replay`
- `python3 -m digester_methane_batch adjudicate [--seed S] [--items N] [--batches B] [--latency-cap-ms F] [--memory-cap-mib F] [--out PATH] [--markdown-out PATH]`
- `python3 -m digester_methane_batch serve [--host HOST] [--port PORT] [--db-path PATH]`

`adjudicate` runs the six-check incident ruling (acid routing, tiered sample
policy, batch/direct equivalence under offset/constant-CN, rollback
reconciliation, parity/fault replay, and full-load caps) and exits non-zero
when any check fails; its JSON report is the machine-readable evidence artifact.

## 6. Deferred Phase-2 Capabilities

- **Asynchronous Multi-Region Checkpoint Replication**: Cross-plant reconciliation of `digester_generations` tables is deferred to Phase-2; Phase-1 assumes a single WAL ledger per plant.
- **Automated Regime Switching**: Switching between mesophilic and thermophilic `AcidosisDriftConfig` presets currently requires explicit configuration reload rather than online regime classification.
- **Continuous PLC/SCADA Ingestion**: Real-time broker consumers are out of scope for Phase-1 and will attach to `SlurryFeedSliceService` in Phase-2.
