#!/usr/bin/env python3
"""Tiny static + streaming-proxy server for the qtts streaming demo.

The page is served from this process, and ``POST /api/speech`` is relayed to
``qtts serve`` (through an SSH tunnel or a LAN address).  Relay is chunk-by-
chunk: every upstream SSE event reaches the browser as soon as it arrives, so
the latency the demo measures is the real one.

Usage:
    python3 server.py --upstream http://127.0.0.1:8101 --port 8765
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_ERROR_BYTES = 1024 * 1024
READ_SIZE = 32 * 1024


class DemoHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "qtts-demo/1.0"
    # Small SSE chunks must not sit in the kernel waiting for ACKs.
    disable_nagle_algorithm = True

    # -- helpers --------------------------------------------------------- #
    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict, extra: dict | None = None):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self._send(status, body, "application/json; charset=utf-8", extra)

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n" % len(data))
        self.wfile.write(data)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def _proxy_models(self) -> None:
        """Relay ``/v1/models`` so the page knows which checkpoint is live."""
        target = urllib.parse.urlparse(self.server.upstream)
        conn = http.client.HTTPConnection(
            target.hostname, target.port or 80, timeout=5
        )
        path = target.path.rstrip("/") + "/v1/models"
        headers = {"Host": target.netloc, "Accept": "application/json"}
        token = self.server.upstream_token
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            body = resp.read(MAX_ERROR_BYTES)
        except OSError as exc:
            conn.close()
            self._send_json(502, {"ok": False, "error": f"upstream unavailable: {exc}"})
            return
        conn.close()
        try:
            models = json.loads(body)
        except ValueError:
            self._send_json(
                502, {"ok": False, "error": body.decode("utf-8", "replace")}
            )
            return
        self._send_json(
            200 if resp.status == 200 else 502,
            {"ok": resp.status == 200, "models": models},
        )

    # -- routes ---------------------------------------------------------- #
    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {"ok": True, "upstream": self.server.upstream})
            return
        if parsed.path == "/api/info":
            self._proxy_models()
            return
        entry = STATIC.get(parsed.path)
        if entry is None:
            self._send(404, b"not found\n", "text/plain; charset=utf-8")
            return
        name, ctype = entry
        try:
            body = (HERE / name).read_bytes()
        except OSError as exc:
            self._send(500, str(exc).encode(), "text/plain; charset=utf-8")
            return
        self._send(200, body, ctype)

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/speech":
            self._send(404, b"not found\n", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._send_json(400, {"error": "invalid request body size"})
            return
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
        except ValueError:
            self._send_json(400, {"error": "body is not JSON"})
            return
        if not isinstance(payload, dict) or not payload.get("input"):
            self._send_json(400, {"error": "input is required"})
            return
        self._proxy(payload)

    def _proxy(self, payload: dict) -> None:
        target = urllib.parse.urlparse(self.server.upstream)
        conn = http.client.HTTPConnection(
            target.hostname, target.port or 80, timeout=600
        )
        path = target.path.rstrip("/") + "/v1/audio/speech"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, audio/*",
            "Host": target.netloc,
        }
        token = self.server.upstream_token
        if token:
            headers["Authorization"] = f"Bearer {token}"
        # Mark the request as forwarded, for logging on the qtts side.
        headers["X-Forwarded-For"] = self.client_address[0]
        data = json.dumps(payload, ensure_ascii=False).encode()
        try:
            conn.request("POST", path, body=data, headers=headers)
            resp = conn.getresponse()
        except OSError as exc:
            conn.close()
            self._send_json(
                502, {"error": f"upstream unavailable: {exc}"}
            )
            return

        if resp.status >= 400:
            detail = resp.read(MAX_ERROR_BYTES)
            try:
                parsed = json.loads(detail)
            except ValueError:
                parsed = {"error": detail.decode("utf-8", "replace")}
            conn.close()
            body = json.dumps(parsed, ensure_ascii=False).encode()
            self.send_response(resp.status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        ctype = resp.getheader("Content-Type") or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        sample_rate = resp.getheader("X-Sample-Rate")
        if sample_rate:
            self.send_header("X-Sample-Rate", sample_rate)
        self.end_headers()
        self.wfile.flush()

        total = 0
        try:
            while True:
                block = resp.read1(READ_SIZE)
                if not block:
                    break
                total += len(block)
                self._chunk(block)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            pass
        finally:
            conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream",
        default=os.environ.get("QTTS_DEMO_UPSTREAM", "http://127.0.0.1:8101"),
        help="qtts serve base URL (default: http://127.0.0.1:8101)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind host")
    parser.add_argument("--port", type=int, default=8765, help="bind port")
    parser.add_argument(
        "--token",
        default=os.environ.get("QTTS_DEMO_TOKEN"),
        help="bearer token for qtts serve (default: QTTS_DEMO_TOKEN)",
    )
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    server.daemon_threads = True
    server.upstream = args.upstream.rstrip("/")
    server.upstream_token = args.token
    print(f"demo: http://{args.host}:{args.port}/  ->  {server.upstream}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
