"""Command-line interface for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .http_api import create_http_server
from .methane_parity_kit import MethaneParityKitService, build_synthetic_digester_feed
from .pipeline import DigesterMethanePipeline, load_default_config


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for digester_methane_batch."""
    parser = argparse.ArgumentParser(
        prog="digester-methane-batch",
        description="Anaerobic digester slurry batch-invariant methane yield pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run an end-to-end commit, retraction, and rollback demo")
    demo_cmd.add_argument("--db-path", default=":memory:", help="SQLite ledger path")
    demo_cmd.add_argument("--count", type=int, default=24, help="Synthetic feed record count")
    demo_cmd.add_argument("--seed", type=int, default=1517, help="Deterministic seed")

    bench_cmd = sub.add_parser("bench", help="Measure throughput, P95 latency, and peak memory")
    bench_cmd.add_argument("--items", type=int, default=240, help="Total telemetry items")
    bench_cmd.add_argument("--batches", type=int, default=8, help="Batch count")

    sub.add_parser("fault-replay", help="Run six-mode parity and rollback fault-injection suite")

    serve_cmd = sub.add_parser("serve", help="Start the stdlib HTTP API server")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_cmd.add_argument(
        "--db-path",
        default=os.environ.get("DIGESTER_DB_PATH", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def run_demo(*, db_path: str = ":memory:", count: int = 24, seed: int = 1517) -> dict[str, object]:
    """Execute a deterministic two-generation commit, tank retraction, and rollback demo."""
    cfg = load_default_config(db_path=db_path)
    pipeline = DigesterMethanePipeline(cfg)
    try:
        feed = build_synthetic_digester_feed(count, seed=seed, acid_tank="bay-west/tank-02")
        half = max(1, len(feed) // 2)
        batch1 = pipeline.commit_batch(
            batch_key=f"demo-gen1-{seed}",
            raw_records=feed[:half],
            expected_generation=0,
            micro_batch_size=3,
        )
        batch2 = pipeline.commit_batch(
            batch_key=f"demo-gen2-{seed}",
            raw_records=feed[half:],
            expected_generation=1,
            micro_batch_size=3,
        )
        retraction = pipeline.retract_tank(
            digester_bay="bay-west",
            tank_id="tank-02",
            reason="acidosis_demo_retraction",
        )
        rollback = pipeline.rollback_version(1)
        parity = pipeline.run_parity_audit(feed, seed=seed)
        final_state = pipeline.query_state()
        return {
            "mode": "demo",
            "batch1_generation": batch1["commit"]["generation"],
            "batch2_generation": batch2["commit"]["generation"],
            "retracted_count": retraction["delta"]["retracted_count"],
            "rollback_epoch": rollback["new_epoch"],
            "six_mode_parity_all_equal": parity.all_equal,
            "final_state": final_state,
        }
    finally:
        pipeline.close()


def run_bench(*, items: int = 240, batches: int = 8) -> dict[str, object]:
    """Run the linear-memory and latency benchmark."""
    kit = MethaneParityKitService()
    report = kit.run_benchmark(items=items, batches=batches)
    return report.to_dict()


def run_fault_replay() -> tuple[int, dict[str, object]]:
    """Run the complete fault-replay suite and return exit code plus JSON payload."""
    kit = MethaneParityKitService()
    report = kit.run_fault_replay()
    return (0 if report.all_passed else 1), report.to_dict()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        result = run_demo(db_path=args.db_path, count=args.count, seed=args.seed)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        result = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        code, result = run_fault_replay()
        print(json.dumps(result, indent=2, sort_keys=True))
        return code

    if args.command == "serve":
        cfg = load_default_config(db_path=args.db_path)
        pipeline = DigesterMethanePipeline(cfg)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 2
