"""Opt-in persistent worker processes that keep models loaded between jobs.

Each warm worker is the same reviewed worker script started once with ``--serve``.
It loads its models, prints ``{"serve_ready": true}`` and then handles one request
at a time: the server writes ``{"request_id": ..., "argv": [...]}`` on stdin and
the worker answers with the usual event lines followed by
``{"request_done": <id>, "ok": <bool>}``.

Process isolation is unchanged: the worker still runs in its own interpreter with
the same environment as a cold worker. Cancellation, a deadline or any protocol
error kills the whole process tree and starts a fresh one in the background, so a
failed job never leaves half-initialized model state behind for the next job.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

LOG = logging.getLogger(__name__)
MAX_LINE_CHARS = 4 * 1024 * 1024


class WarmWorkerError(RuntimeError):
    """The warm worker failed, timed out or was cancelled; it has been restarted."""


class WarmWorkerCancelled(WarmWorkerError):
    pass


def kill_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


class WarmWorker:
    """One persistent worker process; requests are serialized by a lock."""

    def __init__(self, name: str, command: list[str], *, env: dict | None = None,
                 log_path: Path | None = None, ready_timeout: float = 600,
                 max_requests: int = 50, popen_options: dict | None = None):
        if not command or "--serve" not in command:
            raise ValueError("Warm workers must be started in explicit --serve mode")
        if not 1 <= max_requests <= 10000 or not 1 <= ready_timeout <= 3600:
            raise ValueError("Invalid warm worker limits")
        self.name = name
        self.command = list(command)
        self.env = env
        self.log_path = log_path
        self.ready_timeout = ready_timeout
        self.max_requests = max_requests
        self.popen_options = dict(popen_options or {})
        self.lock = threading.Lock()          # serializes requests
        self.state_lock = threading.Lock()    # guards process replacement
        self.process: subprocess.Popen | None = None
        self.events: queue.Queue | None = None
        self.ready = threading.Event()
        self.ready_payload: dict | None = None
        self.requests = 0
        self.closed = False
        self.restarts = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Spawn the process if needed; never blocks on model loading."""
        with self.state_lock:
            if self.closed:
                raise WarmWorkerError(f"{self.name} worker is closed")
            if self.process is not None and self.process.poll() is None:
                return
            log = (self.log_path.open("a", encoding="utf-8") if self.log_path is not None
                   else subprocess.DEVNULL)
            try:
                process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=log, text=True, encoding="utf-8", env=self.env,
                                           **self.popen_options)
            finally:
                if log is not subprocess.DEVNULL:
                    log.close()
            events: queue.Queue = queue.Queue()
            ready = threading.Event()
            self.process, self.events, self.ready = process, events, ready
            self.ready_payload = None
            self.requests = 0
            threading.Thread(target=self._read, args=(process, events, ready), daemon=True,
                             name=f"warm-{self.name}-reader").start()

    def _read(self, process: subprocess.Popen, events: queue.Queue, ready: threading.Event) -> None:
        try:
            while True:
                line = process.stdout.readline(MAX_LINE_CHARS + 1)
                if not line:
                    break
                if len(line) > MAX_LINE_CHARS:
                    events.put({"protocol_error": "line too long"})
                    break
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(message, dict) and message.get("serve_ready") is True and not ready.is_set():
                    self.ready_payload = message
                    ready.set()
                    continue
                events.put(message)
        except (OSError, ValueError):
            pass
        finally:
            events.put(None)

    def restart(self) -> None:
        """Kill the current process (if any) and start a fresh one in the background."""
        with self.state_lock:
            process = self.process
            self.process = None
        if process is not None:
            kill_tree(process)
            for stream in (process.stdin, process.stdout):
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass
        self.restarts += 1
        if not self.closed:
            try:
                self.start()
            except Exception:  # Start failures surface on the next request.
                LOG.warning("Warm %s worker restart failed", self.name)

    def close(self) -> None:
        with self.state_lock:
            self.closed = True
            process = self.process
            self.process = None
        if process is None:
            return
        try:
            if process.poll() is None and process.stdin:
                process.stdin.write(json.dumps({"stop": True}) + "\n")
                process.stdin.flush()
                process.wait(timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        kill_tree(process)
        for stream in (process.stdin, process.stdout):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass

    def alive(self) -> bool:
        process = self.process
        return process is not None and process.poll() is None

    # -- requests ----------------------------------------------------------
    def wait_ready(self, cancel=None, deadline: float | None = None) -> dict:
        self.start()
        limit = time.monotonic() + self.ready_timeout
        if deadline is not None:
            limit = min(limit, deadline)
        while not self.ready.wait(.1):
            if cancel is not None and cancel.is_set():
                raise WarmWorkerCancelled(f"{self.name} worker start cancelled")
            process = self.process
            if process is None or process.poll() is not None:
                self.restart()
                raise WarmWorkerError(f"{self.name} worker exited while loading models")
            if time.monotonic() > limit:
                self.restart()
                raise WarmWorkerError(f"{self.name} worker did not become ready in time")
        return dict(self.ready_payload or {})

    def submit(self, argv: list[str], *, cancel=None, deadline: float | None = None,
               on_event: Callable[[dict], None] | None = None) -> dict:
        """Run one request; on cancellation, deadline or failure restart the worker."""
        if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
            raise ValueError("Warm worker request must be an argument list")
        with self.lock:
            self.wait_ready(cancel, deadline)
            process, events = self.process, self.events
            request_id = uuid.uuid4().hex
            try:
                process.stdin.write(json.dumps({"request_id": request_id, "argv": argv}) + "\n")
                process.stdin.flush()
            except (OSError, ValueError, AttributeError) as exc:
                self.restart()
                raise WarmWorkerError(f"{self.name} worker stopped accepting requests") from exc
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise WarmWorkerCancelled(f"{self.name} worker request cancelled")
                    if deadline is not None and time.monotonic() > deadline:
                        raise WarmWorkerError(f"{self.name} worker request timed out")
                    try:
                        message = events.get(timeout=.2)
                    except queue.Empty:
                        continue
                    if message is None:
                        raise WarmWorkerError(f"{self.name} worker exited during a request")
                    if not isinstance(message, dict) or "protocol_error" in message:
                        raise WarmWorkerError(f"{self.name} worker protocol error")
                    if "request_done" in message:
                        if message["request_done"] != request_id:
                            raise WarmWorkerError(f"{self.name} worker answered another request")
                        break
                    if on_event is not None:
                        on_event(message)
            except BaseException:
                self.restart()
                raise
            self.requests += 1
            if message.get("ok") is not True or self.requests >= self.max_requests:
                # Never reuse a process after a failed request; also bound leaks.
                self.restart()
            return message
