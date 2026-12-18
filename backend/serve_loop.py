"""Worker side of the opt-in warm-worker protocol (see backend/warm_workers.py).

Stdout carries JSON lines only. After models load the worker prints
``{"serve_ready": true}``; each stdin request ``{"request_id", "argv"}`` is
handled to completion and answered with ``{"request_done": id, "ok": bool}``.
A malformed request or ``{"stop": true}`` ends the loop.
"""
from __future__ import annotations

import json
import sys
from typing import Callable

MAX_REQUEST_CHARS = 256 * 1024


def emit_line(message: dict) -> None:
    print(json.dumps(message), flush=True)


def serve(handle: Callable[[list[str]], bool], ready: dict | None = None, *, stdin=None) -> int:
    stdin = sys.stdin if stdin is None else stdin
    emit_line({"serve_ready": True, **(ready or {})})
    while True:
        line = stdin.readline(MAX_REQUEST_CHARS + 1)
        if not line or len(line) > MAX_REQUEST_CHARS:
            return 0
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            return 2
        if not isinstance(request, dict) or request.get("stop") is True:
            return 0
        request_id, argv = request.get("request_id"), request.get("argv")
        if (not isinstance(request_id, str) or not 1 <= len(request_id) <= 64
                or not isinstance(argv, list) or not all(isinstance(item, str) for item in argv)):
            return 2
        try:
            ok = handle(argv) is True
        except (Exception, SystemExit):  # The handler reports its own bounded error event.
            ok = False
        emit_line({"request_done": request_id, "ok": ok})
