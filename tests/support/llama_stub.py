#!/usr/bin/env python3
"""Stub process that mimics llama-server for integration tests.

Filename contains ``llama`` so legacy PID cmdline checks can match.
Never downloads weights — temporary ports and child sleeps only.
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="llama_stub")
    parser.add_argument("-m", "--model", default="stub-model.gguf")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("-c", "--ctx-size", type=int, default=512)
    parser.add_argument("-np", "--parallel", type=int, default=1)
    parser.add_argument("-a", "--alias", default="")
    parser.add_argument(
        "--mode",
        choices=("hold", "exit-early", "spawn-child"),
        default="hold",
    )
    parser.add_argument("--exit-code", type=int, default=1)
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
    model_id = args.alias.strip() or Path(args.model).name

    def _handle_signal(signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if args.mode == "exit-early":
        _write_ready(args.ready_file)
        return args.exit_code

    children: list[subprocess.Popen[bytes]] = []
    if args.mode == "spawn-child":
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(3600)"],
            start_new_session=False,
        )
        children.append(child)
        if args.child_pid_file:
            Path(args.child_pid_file).write_text(str(child.pid) + "\n", encoding="utf-8")

    httpd: ThreadingHTTPServer | None = None
    if args.serve_http:

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *fmt_args: object) -> None:  # noqa: A003
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.split("?", 1)[0] == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.split("?", 1)[0] == "/v1/models":
                    payload = {"data": [{"id": model_id, "object": "model"}]}
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.split("?", 1)[0] == "/v1/chat/completions":
                    self.send_response(405)
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path.split("?", 1)[0] != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                payload = {
                    "choices": [{"message": {"role": "assistant", "content": "inference-ok"}}],
                    "usage": {"completion_tokens": 2},
                }
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer((args.host, args.port), Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
    elif args.port:
        # Bind so port-in-use checks see us without serving HTTP.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((args.host, args.port))
        sock.listen(1)

    _write_ready(args.ready_file)
    try:
        _hold(stop)
    finally:
        if httpd is not None:
            httpd.shutdown()
        for child in children:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
