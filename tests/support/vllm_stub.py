#!/usr/bin/env python3
"""Stub process that mimics a long-lived vLLM server for integration tests.

The filename contains ``vllm`` so legacy PID-file cmdline checks can match.
Never touches real system services — only temporary ports and child sleeps.
Supports fault-injection modes for reliability tests.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="vllm_stub")
    parser.add_argument("serve")
    parser.add_argument("model", default="stub-model", nargs="?")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=(
            "hold",
            "exit-early",
            "spawn-child",
            "init-crash",
            "flaky-health",
            "ready-then-500",
        ),
        default="hold",
    )
    parser.add_argument("--exit-code", type=int, default=1)
    parser.add_argument("--init-delay-seconds", type=float, default=0.15)
    parser.add_argument(
        "--fail-health-times",
        type=int,
        default=2,
        help="For flaky-health: number of /health failures before success.",
    )
    parser.add_argument("--serve-http", action="store_true")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--child-pid-file", default="")
    return parser.parse_args(argv)


def _write_ready(path: str) -> None:
    if not path:
        return
    Path(path).write_text(str(os.getpid()), encoding="utf-8")


def _hold(stop: threading.Event) -> None:
    while not stop.is_set():
        stop.wait(0.05)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(argv) if argv is not None else sys.argv[1:])
    stop = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if args.mode == "exit-early":
        _write_ready(args.ready_file)
        return args.exit_code

    if args.mode == "init-crash":
        # Simulate crash during model initialization after a short delay.
        _write_ready(args.ready_file)
        time.sleep(max(0.0, args.init_delay_seconds))
        return args.exit_code

    children: list[subprocess.Popen[bytes]] = []
    if args.mode == "spawn-child":
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(3600)"],
            start_new_session=False,
        )
        children.append(child)
        if args.child_pid_file:
            Path(args.child_pid_file).write_text(str(child.pid), encoding="utf-8")

    health_failures_remaining = {
        "count": max(0, args.fail_health_times) if args.mode == "flaky-health" else 0
    }
    inference_status = 500 if args.mode == "ready-then-500" else 200
    serve_http = args.serve_http or args.mode in {"flaky-health", "ready-then-500"}

    server: ThreadingHTTPServer | None = None
    if serve_http:
        model = args.model

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *fmt_args: object) -> None:  # noqa: A003
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/health"):
                    if health_failures_remaining["count"] > 0:
                        health_failures_remaining["count"] -= 1
                        self.send_response(503)
                        self.end_headers()
                        self.wfile.write(b"warming")
                        return
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                    return
                if self.path.startswith("/v1/models"):
                    body = json.dumps({"data": [{"id": model}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if not self.path.startswith("/v1/chat/completions"):
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if inference_status != 200:
                    self.send_response(inference_status)
                    self.end_headers()
                    self.wfile.write(b'{"error":"injected failure"}')
                    return
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "inference-ok",
                                }
                            }
                        ],
                        "usage": {"completion_tokens": 2},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer((args.host, args.port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
    elif args.port > 0:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((args.host, args.port))
        sock.listen(1)

        def _accept_loop() -> None:
            sock.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = sock.accept()
                    conn.close()
                except TimeoutError:
                    continue
                except OSError:
                    break
            sock.close()

        threading.Thread(target=_accept_loop, daemon=True).start()

    _write_ready(args.ready_file)
    _hold(stop)

    if server is not None:
        server.shutdown()
    for child in children:
        child.send_signal(signal.SIGTERM)
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
