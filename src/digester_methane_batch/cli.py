"""Command-line interface for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .adjudication import DEFAULT_BATCHES, DEFAULT_ITEMS, run_adjudication, render_markdown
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

    adjudicate_cmd = sub.add_parser(
        "adjudicate",
        help="Systematically adjudicate acid routing, batch/direct equivalence, rollback reconciliation, and caps",
    )
    adjudicate_cmd.add_argument("--seed", type=int, default=1517, help="Deterministic scenario seed")
    adjudicate_cmd.add_argument("--items", type=int, default=DEFAULT_ITEMS, help="Full-load telemetry item count")
    adjudicate_cmd.add_argument("--batches", type=int, default=DEFAULT_BATCHES, help="Full-load settlement batch count")
    adjudicate_cmd.add_argument("--latency-cap-ms", type=float, default=500.0, help="P95 per-batch latency ceiling (ms)")
    adjudicate_cmd.add_argument("--memory-cap-mib", type=float, default=256.0, help="Peak memory ceiling (MiB RSS)")
    adjudicate_cmd.add_argument("--out", default=None, help="Write the JSON evidence report to this path")
    adjudicate_cmd.add_argument(
        "--markdown-out", default=None, help="Write the Chinese markdown adjudication memo to this path"
    )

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


def run_adjudicate(
    *,
    seed: int = 1517,
    items: int = DEFAULT_ITEMS,
    batches: int = DEFAULT_BATCHES,
    latency_cap_ms: float = 500.0,
    memory_cap_mib: float = 256.0,
    out: str | None = None,
    markdown_out: str | None = None,
) -> tuple[int, dict[str, object]]:
    """Run the systematic incident adjudication and optionally persist evidence."""
    report = run_adjudication(
        seed=seed,
        items=items,
        batches=batches,
        latency_cap_ms=latency_cap_ms,
        memory_cap_mib=memory_cap_mib,
    )
    payload = report.to_dict()
    if out:
        from pathlib import Path

        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    if markdown_out:
        from pathlib import Path

        md_path = Path(markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(report), encoding="utf-8")
    return (0 if report.all_passed else 1), payload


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

    if args.command == "adjudicate":
        code, result = run_adjudicate(
            seed=args.seed,
            items=args.items,
            batches=args.batches,
            latency_cap_ms=args.latency_cap_ms,
            memory_cap_mib=args.memory_cap_mib,
            out=args.out,
            markdown_out=args.markdown_out,
        )
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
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
