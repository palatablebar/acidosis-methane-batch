> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# digester_methane_batch

Anaerobic digestion of food-waste slurry converts volatile organic matter into biogas across parallel mesophilic digester bays and tanks. `digester_methane_batch` is a pure Python 3.11 standard-library batch-processing and regression engine that guarantees exact batch-invariant feature normalization, balanced pairwise `Decimal(prec=32)` tree reduction, exponential-decay L2-clipped methane-yield updates, cross-batch VFA acidosis drift gating, and SQLite WAL checkpoint rollback consistency.

## Local Quickstart & Verification

Run the complete pure-Python test suite and CLI verification commands directly with Python 3.11 (no third-party packages required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
PYTHONPATH=src python3 -m digester_methane_batch demo --count 24 --seed 1517
PYTHONPATH=src python3 -m digester_methane_batch bench --items 240 --batches 8
PYTHONPATH=src python3 -m digester_methane_batch fault-replay
PYTHONPATH=src python3 -m digester_methane_batch adjudicate --seed 1517 --items 2400 --batches 12 \
  --out evidence/adjudication-report.json
PYTHONPATH=src python3 -m digester_methane_batch serve --host 127.0.0.1 --port 8000
```

The `adjudicate` command is the systematic incident ruling for acidosis-overload
events: it verifies through the real commit/HTTP channel that gate-quarantined
tanks never enter the formal weights (the routed digest equals a direct
settlement on gate-clean records), that partitioned batch settlement is
bit-exact equal to direct settlement under steady / large-temperature-offset /
constant-CN regimes, that rollback-then-recommit reconciliation stays
fence-consistent and numerically equivalent (including WAL reopen), and that
full-load P95 latency and peak-memory caps hold. It exits non-zero if any
evidence check fails. The full ruling and reproduced figures are in
[`docs/ADJUDICATION.md`](docs/ADJUDICATION.md).

## Architecture & Domain Modules

The package under `src/digester_methane_batch/` is organized into seven physically isolated subpackages arranged as an acyclic dependency graph:

- `slurry_feed_slice`: Ingests digester feed telemetry (`volatile_solids_pct`, `cn_ratio`, `tank_temp_c`, `vfa_alk_ratio`, `methane_yield_m3_per_kg_vs`), enforces causal retention-window cutoffs, filters flush-line padding and non-finite/sentinel readings, and shards records deterministically by canonical `(digester_bay, tank_id, feed_seq)` key.
- `biogas_yield_norm`: Fits median-anchored offset-invariant feature scaling in high-precision `Decimal` arithmetic with zero-variance and empty-tank guards, plus epoch-fenced rollback restoration.
- `tank_shard_reduce`: Executes balanced pairwise `Decimal(prec=32)` binary tree reduction over canonically sorted keys and supports lossless late-tank retraction deltas.
- `methanogen_step`: Accumulates per-sample regression gradients across micro-batches in canonical order, applies L2 norm clipping and exponential-decay learning rates, and atomically wipes staged buffers on version rollback.
- `acidosis_drift_gate`: Scores per-tank acidosis risk with max-shifted overflow/underflow-safe weighting, quarantines acidifying or robust-outlier tanks, tracks cross-batch VFA drift, and enforces inoculum generation fencing.
- `digester_ckpt_db`: Persists generation checkpoints, batch commits, and tank retractions in SQLite WAL mode using `BEGIN IMMEDIATE` optimistic generation concurrency, idempotent `batch_key` replay detection, and atomic rollback epoch increments.
- `methane_parity_kit`: Verifies six-mode parity (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), executes multi-module rollback fault replays, and benchmarks throughput, P95 latency, and bounded `tracemalloc` peak memory.

Top-level orchestration lives in `pipeline.py`, `http_api.py`, `cli.py`, and the
`adjudication.py` evidence harness. `DigesterMethanePipeline.commit_batch`
runs an audit/monitoring plane over every valid record (complete envelope and
drift gate, preserving late retraction reconciliation) and a formal modeling
plane that fits calibration and applies the gradient step only to tanks the
acidosis gate did not quarantine; its `settlement_routing` response block
reports the tiered ruling (`nominal`, `quarantined_continue`,
`thin_sample_hold`, `all_quarantined_hold`, `routing_disabled`).
`settle_batch_window` settles a multi-batch constant-regime window with one
global calibration and one canonical step, giving batch-vs-direct bit-exact
equivalence.

## HTTP API & Configuration

Runtime defaults are stored in `config/defaults.json` and can be overridden programmatically through `DigesterPipelineConfig`. When serving via `python3 -m digester_methane_batch serve`, the `ThreadingHTTPServer` exposes:

- `GET /healthz`: Liveness probe returning head generation and active epoch.
- `GET /routes`: Machine-readable list of supported API endpoints.
- `GET /api/v1/digesters/state`: Current ledger head, WAL mode, weights, calibration, and drift baseline.
- `POST /api/v1/digesters/commit`: Commit a telemetry batch with optimistic `expected_generation` checking and idempotent `batch_key` handling.
- `POST /api/v1/digesters/rollback`: Atomically roll back to an earlier committed generation and fence downstream modules.
- `POST /api/v1/digesters/retract`: Apply a late-tank retraction delta against the active generation.
- `POST /api/v1/digesters/parity`: Run six-mode batch invariance verification and return checksum comparisons.

## Phase-2 Roadmap

Planned Phase-2 extensions documented in `docs/DESIGN.md` and `docs/SPEC.md` include:

1. Multi-site anaerobic plant federation synchronizing generation snapshots across regional plants.
2. Dual-regime mesophilic/thermophilic calibration switching for seasonal digester temperature transitions.
3. Streaming SCADA telemetry bridge ingesting continuous PLC feed frames into windowed retention slices.

## Optional Container Deployment

An optional container configuration is provided for isolated deployment mapping host port `18586` to container port `8000`:

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18586/healthz
```
