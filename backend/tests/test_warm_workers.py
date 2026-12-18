"""Warm worker lifecycle with a real child process and the real serve loop; no models."""
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

from backend.warm_workers import WarmWorker, WarmWorkerCancelled, WarmWorkerError

BACKEND = Path(__file__).resolve().parents[1]
FIXTURE = r'''
import os, sys, time
sys.path.insert(0, sys.argv[1])
from serve_loop import emit_line, serve
time.sleep(float(sys.argv[2]))  # simulated model loading

def handle(argv):
    emit_line({"echo": argv, "pid": os.getpid()})
    if "fail" in argv:
        emit_line({"error": "fixture failure"})
        return False
    if "sleep" in argv:
        time.sleep(30)
    if "crash" in argv:
        os._exit(3)
    if "exit" in argv:
        raise SystemExit(2)
    return True

serve(handle, {"fixture": True})
'''


class WarmWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.script = Path(self.temp.name) / "fixture_worker.py"
        self.script.write_text(FIXTURE, encoding="utf-8")
        self.workers = []

    def tearDown(self):
        for worker in self.workers:
            worker.close()
        self.temp.cleanup()

    def worker(self, load_seconds=0.0, **options):
        worker = WarmWorker("fixture", [sys.executable, "-u", str(self.script), str(BACKEND),
                                        str(load_seconds), "--serve"], **options)
        self.workers.append(worker)
        return worker

    def test_requests_reuse_one_loaded_process_and_deliver_events_in_order(self):
        worker = self.worker(.2)
        worker.start()
        events = []
        first = worker.submit(["a", "b"], on_event=events.append)
        second = worker.submit(["c"], on_event=events.append)
        self.assertTrue(first["ok"] and second["ok"])
        self.assertEqual([event["echo"] for event in events], [["a", "b"], ["c"]])
        self.assertEqual(events[0]["pid"], events[1]["pid"])
        self.assertEqual(worker.wait_ready()["fixture"], True)

    def test_failed_request_is_reported_and_never_reuses_the_process(self):
        worker = self.worker()
        events = []
        result = worker.submit(["fail"], on_event=events.append)
        self.assertFalse(result["ok"])
        self.assertIn({"error": "fixture failure"}, events)
        after = []
        self.assertTrue(worker.submit(["ok"], on_event=after.append)["ok"])
        self.assertNotEqual(events[0]["pid"], after[0]["pid"])

    def test_handler_system_exit_is_a_failed_request_not_a_dead_loop(self):
        worker = self.worker()
        self.assertFalse(worker.submit(["exit"])["ok"])
        self.assertTrue(worker.submit(["ok"])["ok"])

    def test_cancellation_kills_and_restarts_worker(self):
        worker = self.worker()
        cancel = threading.Event()
        timer = threading.Timer(.3, cancel.set)
        timer.start()
        started = time.monotonic()
        try:
            with self.assertRaises(WarmWorkerCancelled):
                worker.submit(["sleep"], cancel=cancel)
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - started, 10)
        self.assertTrue(worker.submit(["ok"])["ok"])
        self.assertGreaterEqual(worker.restarts, 1)

    def test_deadline_and_crash_raise_then_recover(self):
        worker = self.worker()
        with self.assertRaisesRegex(WarmWorkerError, "timed out"):
            worker.submit(["sleep"], deadline=time.monotonic() + .3)
        with self.assertRaisesRegex(WarmWorkerError, "exited"):
            worker.submit(["crash"])
        self.assertTrue(worker.submit(["ok"])["ok"])

    def test_slow_model_loading_respects_cancel_and_ready_timeout(self):
        worker = self.worker(30, ready_timeout=1)
        with self.assertRaisesRegex(WarmWorkerError, "ready"):
            worker.submit(["ok"])
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(WarmWorkerCancelled):
            worker.submit(["ok"], cancel=cancel)

    def test_request_budget_restarts_process(self):
        worker = self.worker(max_requests=2)
        pids = []
        for _ in range(3):
            worker.submit(["ok"], on_event=lambda event: pids.append(event["pid"]))
        self.assertEqual(pids[0], pids[1])
        self.assertNotEqual(pids[1], pids[2])

    def test_rejects_non_serve_commands_and_non_string_arguments(self):
        with self.assertRaises(ValueError):
            WarmWorker("fixture", [sys.executable, str(self.script)])
        worker = self.worker()
        with self.assertRaises(ValueError):
            worker.submit(["ok", 3])

    def test_close_stops_the_process(self):
        worker = self.worker()
        worker.submit(["ok"])
        process = worker.process
        worker.close()
        self.assertIsNotNone(process.poll())
        with self.assertRaises(WarmWorkerError):
            worker.submit(["ok"])


if __name__ == "__main__":
    unittest.main()
