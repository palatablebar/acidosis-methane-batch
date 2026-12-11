"""Pure-stdlib ThreadingHTTPServer API and socket-free dispatcher."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .digester_ckpt_db import (
    BatchKeyConflictError,
    OptimisticConflictError,
    UnknownGenerationError,
)
from .methane_parity_kit import build_synthetic_digester_feed
from .pipeline import DigesterMethanePipeline
from .tank_shard_reduce import ReductionRetractionError

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and head generation"},
    {"method": "GET", "path": "/routes", "description": "List available HTTP API routes"},
    {"method": "GET", "path": "/api/v1/digesters/state", "description": "Inspect checkpoint ledger and subsystem state"},
    {"method": "POST", "path": "/api/v1/digesters/commit", "description": "Commit a slurry telemetry batch with optimistic generation concurrency"},
    {"method": "POST", "path": "/api/v1/digesters/rollback", "description": "Atomically roll back ledger and downstream module state"},
    {"method": "POST", "path": "/api/v1/digesters/parity", "description": "Run six-mode batch invariance parity audit"},
    {"method": "POST", "path": "/api/v1/digesters/retract", "description": "Apply a late-tank retraction delta to the active generation"},
)


class DigesterHttpDispatcher:
    """Routes HTTP requests to pipeline operations without requiring live sockets."""

    def __init__(self, pipeline: DigesterMethanePipeline) -> None:
        self._pipeline = pipeline

    def _parse_json_body(self, body: bytes) -> dict[str, Any]:
        if not body or not body.strip():
            return {}
        decoded = json.loads(body.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("Request JSON body must be an object")
        return decoded

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Execute an HTTP request and return (status_code, response_dict)."""
        path = urlparse(raw_path).path
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                state = self._pipeline.query_state()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "digester_methane_batch",
                    "head_generation": state["head_generation"],
                    "active_epoch": state["active_epoch"],
                }

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(API_ROUTES)}

            if verb == "GET" and path == "/api/v1/digesters/state":
                return int(HTTPStatus.OK), self._pipeline.query_state()

            if verb == "POST" and path == "/api/v1/digesters/commit":
                payload = self._parse_json_body(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                records = payload.get("records")
                if not isinstance(records, list):
                    raise ValueError("'records' must be a JSON list")
                result = self._pipeline.commit_batch(
                    batch_key=batch_key,
                    raw_records=records,
                    expected_generation=payload.get("expected_generation"),
                    causal_cutoff_ts_s=payload.get("causal_cutoff_ts_s"),
                    micro_batch_size=payload.get("micro_batch_size"),
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/digesters/rollback":
                payload = self._parse_json_body(body)
                if "target_generation" not in payload:
                    raise ValueError("'target_generation' is required")
                result = self._pipeline.rollback_version(int(payload["target_generation"]))
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/digesters/parity":
                payload = self._parse_json_body(body)
                seed = int(payload.get("seed", 1517))
                if "records" in payload and isinstance(payload["records"], list):
                    report = self._pipeline.run_parity_audit(payload["records"], seed=seed)
                else:
                    count = int(payload.get("count", 24))
                    synthetic = build_synthetic_digester_feed(count, seed=seed)
                    report = self._pipeline.run_parity_audit(synthetic, seed=seed)
                return int(HTTPStatus.OK), report.to_dict()

            if verb == "POST" and path == "/api/v1/digesters/retract":
                payload = self._parse_json_body(body)
                bay = str(payload.get("digester_bay", "")).strip()
                tank = str(payload.get("tank_id", "")).strip()
                if not bay or not tank:
                    raise ValueError("'digester_bay' and 'tank_id' are required")
                reason = str(payload.get("reason", "late_acidosis_retraction"))
                result = self._pipeline.retract_tank(
                    digester_bay=bay, tank_id=tank, reason=reason
                )
                return int(HTTPStatus.OK), result

            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "detail": f"Unsupported route {verb} {path}",
            }

        except (OptimisticConflictError, BatchKeyConflictError) as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": "conflict",
                "detail": str(exc),
            }
        except (UnknownGenerationError, ReductionRetractionError) as exc:
            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "detail": str(exc),
            }
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": "bad_request",
                "detail": str(exc),
            }


def create_http_server(
    host: str,
    port: int,
    pipeline: DigesterMethanePipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer backed by DigesterHttpDispatcher."""
    dispatcher = DigesterHttpDispatcher(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = dispatcher.dispatch(method, self.path, body)
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)
