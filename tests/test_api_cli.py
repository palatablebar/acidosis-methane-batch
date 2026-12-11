"""Unit tests for HTTP API dispatcher, ephemeral-port HTTP server, and CLI subcommands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from digester_methane_batch.cli import main as cli_main
from digester_methane_batch.http_api import DigesterHttpDispatcher, create_http_server
from digester_methane_batch.methane_parity_kit import build_synthetic_digester_feed
from digester_methane_batch.pipeline import DigesterMethanePipeline, DigesterPipelineConfig


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = DigesterMethanePipeline(DigesterPipelineConfig(db_path=":memory:"))
        self.dispatcher = DigesterHttpDispatcher(self.pipeline)
        self.feed = [r.to_dict() for r in build_synthetic_digester_feed(12, seed=1517)]

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        code, health = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["head_generation"], 0)

        code_r, routes = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/digesters/commit", paths)
        self.assertIn("/api/v1/digesters/rollback", paths)

    def test_commit_state_retract_and_rollback_http_workflow(self) -> None:
        body1 = json.dumps(
            {"batch_key": "api-b1", "records": self.feed[:6], "expected_generation": 0}
        ).encode("utf-8")
        c1, r1 = self.dispatcher.dispatch("POST", "/api/v1/digesters/commit", body1)
        self.assertEqual(c1, 200)
        self.assertEqual(r1["commit"]["generation"], 1)

        body2 = json.dumps(
            {"batch_key": "api-b2", "records": self.feed[6:], "expected_generation": 1}
        ).encode("utf-8")
        c2, r2 = self.dispatcher.dispatch("POST", "/api/v1/digesters/commit", body2)
        self.assertEqual(c2, 200)
        self.assertEqual(r2["commit"]["generation"], 2)

        rb_body = json.dumps({"target_generation": 1}).encode("utf-8")
        c_rb, r_rb = self.dispatcher.dispatch("POST", "/api/v1/digesters/rollback", rb_body)
        self.assertEqual(c_rb, 200)
        self.assertEqual(r_rb["new_epoch"], 2)

        c_st, st = self.dispatcher.dispatch("GET", "/api/v1/digesters/state")
        self.assertEqual(c_st, 200)
        self.assertEqual(st["head_generation"], 1)
        self.assertEqual(st["active_epoch"], 2)

    def test_http_conflict_and_bad_request_status_codes(self) -> None:
        body1 = json.dumps(
            {"batch_key": "api-c1", "records": self.feed[:4], "expected_generation": 0}
        ).encode("utf-8")
        self.dispatcher.dispatch("POST", "/api/v1/digesters/commit", body1)

        stale = json.dumps(
            {"batch_key": "api-c2", "records": self.feed[4:8], "expected_generation": 0}
        ).encode("utf-8")
        c_stale, _ = self.dispatcher.dispatch("POST", "/api/v1/digesters/commit", stale)
        self.assertEqual(c_stale, 409)

        c_bad, _ = self.dispatcher.dispatch("POST", "/api/v1/digesters/commit", b"{bad")
        self.assertEqual(c_bad, 400)

    def test_parity_endpoint_returns_all_equal(self) -> None:
        body = json.dumps({"seed": 42, "count": 12}).encode("utf-8")
        code, payload = self.dispatcher.dispatch("POST", "/api/v1/digesters/parity", body)
        self.assertEqual(code, 200)
        self.assertTrue(payload["all_equal"])

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_commands(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo", "--count", "12", "--seed", "7"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["six_mode_parity_all_equal"])
        self.assertEqual(demo_out["final_state"]["head_generation"], 1)

        buf_bench = io.StringIO()
        with contextlib.redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "48", "--batches", "4"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertTrue(bench_out["linear_memory_ok"])

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])


if __name__ == "__main__":
    unittest.main()
