"""Minimal HTTP API for manual corrections and diagnostics (stdlib only).

    POST /correct   {"action": "should_be_on" | "should_be_off",
                     "camera": "DemoB",        # optional, default all cameras
                     "reason": "it was dark",         # optional
                     "window_seconds": 300}           # optional relabel window
    GET  /status    current daemon state, decisions, model summary
    GET  /model     model accuracy, feature importances, sample counts
    GET  /health    liveness probe

Corrections relabel recent samples for the affected camera(s) and request a retrain, so
"the lights should have been on" is learned rather than argued with.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional

MAX_BODY_BYTES = 8192


class CorrectionServer:
    def __init__(
        self,
        classifier,
        state_provider: Callable[[], Dict[str, Any]],
        host: str = "0.0.0.0",
        port: int = 8099,
    ):
        self.classifier = classifier
        self.state_provider = state_provider
        self.host = host
        self.port = port
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # -------------------------------------------------------------- lifecycle

    def start(self) -> bool:
        try:
            handler = self._build_handler()
            self._server = ThreadingHTTPServer((self.host, self.port), handler)
            self._server.daemon_threads = True
            self._thread = threading.Thread(
                target=self._server.serve_forever, name="correction-server", daemon=True
            )
            self._thread.start()
            print(f"[API] Correction server listening on {self.host}:{self.port}")
            return True
        except OSError as exc:
            print(f"[API] Could not start correction server on {self.host}:{self.port}: {exc}")
            self._server = None
            return False

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def handle_request(self, method: str, path: str, body: Optional[str]) -> tuple:
        """Route a request without going through HTTP (used by tests)."""
        if method == "GET" and path == "/health":
            return 200, {"ok": True, "timestamp": time.time()}
        if method == "GET" and path == "/status":
            return 200, self.state_provider()
        if method == "GET" and path == "/model":
            return 200, self.classifier.model_info()
        if method == "POST" and path == "/correct":
            return self._handle_correction(body)
        return 404, {"error": f"unknown route {method} {path}"}

    def _handle_correction(self, body: Optional[str]) -> tuple:
        try:
            payload = json.loads(body or "{}")
        except ValueError:
            return 400, {"error": "body must be JSON"}
        if not isinstance(payload, dict):
            return 400, {"error": "body must be a JSON object"}

        action = payload.get("action")
        if not action:
            return 400, {"error": "action is required (should_be_on | should_be_off)"}
        camera = payload.get("camera")
        reason = str(payload.get("reason") or "")
        try:
            window = float(payload.get("window_seconds", 300.0))
        except (TypeError, ValueError):
            return 400, {"error": "window_seconds must be a number"}

        try:
            result = self.classifier.apply_correction(
                action=action,
                camera_id=camera,
                reason=reason,
                window_seconds=window,
            )
        except ValueError as exc:
            return 400, {"error": str(exc)}
        except Exception as exc:  # storage failure must not kill the daemon
            return 500, {"error": f"correction failed: {exc}"}

        print(f"[API] Correction {action} applied ({reason or 'no reason'}) -> {result['label']}")
        return 200, {"ok": True, "retrain_requested": True, **result}

    # ----------------------------------------------------------------- server

    def _build_handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "VAILCorrectionAPI/1.0"

            def _respond(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, default=str).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):  # noqa: N802 - http.server API
                status, payload = outer.handle_request("GET", self.path.split("?")[0], None)
                self._respond(status, payload)

            def do_POST(self):  # noqa: N802 - http.server API
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                if length > MAX_BODY_BYTES:
                    self._respond(413, {"error": "body too large"})
                    return
                raw = self.rfile.read(length).decode("utf-8") if length else ""
                status, payload = outer.handle_request(
                    "POST", self.path.split("?")[0], raw
                )
                self._respond(status, payload)

            def log_message(self, fmt, *args):
                print(f"[API] {self.address_string()} - {fmt % args}")

        return Handler
