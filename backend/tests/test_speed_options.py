"""Opt-in speed paths: stride interpolation, encoder choice, settings, gate preloading."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend import worker
from backend.jobs import Job, JobManager
from backend.settings import Settings


class StrideInterpolationTests(unittest.TestCase):
    def spool(self, folder, records):
        path = Path(folder) / "track-observations.jsonl"
        path.write_text("".join(json.dumps({"frame": i, "detections": dets}) + "\n"
                                for i, dets in enumerate(records)), encoding="utf-8")
        return path

    def test_only_stride_skipped_gaps_between_two_observations_are_filled(self):
        a = {"box": [0, 0, 10, 10], "confidence": .9, "track_id": 1}
        b = {"box": [10, 20, 30, 40], "confidence": .7, "track_id": 1}
        with tempfile.TemporaryDirectory() as folder:
            path = self.spool(folder, [[a], [], [b], [], [], [dict(b, track_id=2)], [], [dict(b, track_id=2)]])
            # Frame 1 was skipped by the stride; frames 3-4 are a real miss of track 1;
            # frame 6 lies between two observations of track 2 but was gate-skipped.
            added = worker.interpolate_skipped_boxes(path, {1, 3}, 2)
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(added, 1)
        self.assertEqual(records[1]["detections"], [{"box": [5, 10, 20, 25], "confidence": .7,
                                                      "track_id": 1, "interpolated": True}])
        self.assertEqual([len(record["detections"]) for record in records], [1, 1, 1, 0, 0, 1, 0, 1])


class EncoderTests(unittest.TestCase):
    def test_default_is_unchanged_x264_and_nvenc_falls_back_when_unavailable(self):
        args = SimpleNamespace(ffmpeg="ffmpeg")
        codec, name = worker.video_encoder_arguments(args)
        self.assertEqual((codec[:2], name), (["-c:v", "libx264"], "libx264"))
        args.video_encoder = "h264_nvenc"
        with patch.object(worker, "nvenc_available", return_value=True):
            codec, name = worker.video_encoder_arguments(args)
        self.assertEqual((codec[:2], name), (["-c:v", "h264_nvenc"], "h264_nvenc"))
        with patch.object(worker, "nvenc_available", return_value=False):
            codec, name = worker.video_encoder_arguments(args)
        self.assertEqual((codec[:2], name), (["-c:v", "libx264"], "libx264_nvenc_unavailable"))

    def test_worker_rejects_out_of_range_speed_arguments(self):
        parser = worker.build_parser()
        base = ["--input", "in", "--output", "out", "--weights", "w", "--breed-weights", "b", "--ffmpeg", "f",
                "--imgsz", "640", "--breed-imgsz", "640"]
        worker.validate_arguments(parser.parse_args(base + ["--detect-stride-frames", "2", "--dog-batch", "16"]))
        for extra in (["--detect-stride-frames", "5"], ["--dog-batch", "17"]):
            with self.assertRaises(ValueError):
                worker.validate_arguments(parser.parse_args(base + extra))
        with self.assertRaises(ValueError):  # Cold runs still need explicit paths.
            worker.validate_arguments(parser.parse_args(base[4:]))


class SpeedSettingsTests(unittest.TestCase):
    def settings(self, root, **values):
        return Settings(token="t" * 40, runtime=Path(root) / "jobs", weights=Path(root) / "w.pt",
                        inference_python=Path(sys.executable), **values)

    def test_defaults_are_reviewed_behavior_and_invalid_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            settings = self.settings(root)
            self.assertEqual((settings.preload_visual_models, settings.video_encoder,
                              settings.detect_stride_frames, settings.warm_workers), (False, "libx264", 1, False))
            for values in ({"video_encoder": "x265"}, {"detect_stride_frames": 5}, {"detect_stride_frames": True},
                           {"warm_workers": "yes"}, {"preload_visual_models": 1},
                           {"warm_workers": True, "distance_enabled": True, "distance_backend": "depth_pro"}):
                with self.assertRaises(ValueError):
                    self.settings(root, **values)

    def test_load_reads_speed_options(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "server.json"
            path.write_text(json.dumps({"token": "t" * 40, "weights": "w.pt", "breed_weights": "b.pt",
                                        "inference_python": sys.executable, "dog_batch": 16,
                                        "preload_visual_models": True, "video_encoder": "h264_nvenc",
                                        "detect_stride_frames": 2, "warm_workers": True}))
            with patch.dict(os.environ, {"BARK_CONFIG": str(path)}, clear=False):
                os.environ.pop("BARK_API_TOKEN", None)
                settings = Settings.load()
        self.assertEqual((settings.preload_visual_models, settings.video_encoder, settings.detect_stride_frames,
                          settings.warm_workers, settings.dog_batch), (True, "h264_nvenc", 2, True, 16))


FAKE_VISUAL = r'''
import json, pathlib, sys
args = sys.argv
output = pathlib.Path(args[args.index("--output") + 1])
gate = pathlib.Path(args[args.index("--detect-ranges") + 1])
(output.parent / "started.marker").write_text("1")
if "--wait-for-gate" in args:
    print(json.dumps({"status": "waiting_for_gate"}), flush=True)
    if sys.stdin.readline().strip() != "go":
        sys.exit(3)
if not gate.is_file():
    print(json.dumps({"error": "gate missing"}), flush=True); sys.exit(1)
output.write_bytes(b"mp4")
print(json.dumps({"status": "rendering", "performance": {"preloaded": "--wait-for-gate" in args}}), flush=True)
'''


class GatePreloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.script = self.root / "fake_visual.py"
        self.script.write_text(FAKE_VISUAL, encoding="utf-8")
        settings = Settings(token="t" * 40, runtime=self.root / "jobs", weights=self.root / "w.pt",
                            inference_python=Path(sys.executable), process_timeout_seconds=60)
        self.manager = JobManager(settings)
        self.job = Job("job", self.root / "jobs" / "job")
        self.job.directory.mkdir(parents=True)

    def tearDown(self):
        self.manager.close()
        self.temp.cleanup()

    def command(self, job):
        return [sys.executable, str(self.script), "--output", str(job.directory / "result.mp4"),
                "--detect-ranges", str(job.directory / "bark.gate.json")]

    def test_preloaded_worker_waits_for_gate_release_then_renders(self):
        with patch.object(self.manager, "visual_command", side_effect=self.command):
            handle = self.manager.start_visual(self.job, wait_for_gate=True)
            deadline = time.monotonic() + 10
            while not (self.job.directory / "started.marker").exists() and time.monotonic() < deadline:
                time.sleep(.05)
            time.sleep(.3)
            self.assertIsNone(handle["process"].poll())  # Still waiting: no gate yet.
            self.assertFalse((self.job.directory / "result.mp4").exists())
            (self.job.directory / "bark.gate.json").write_text("{}")
            self.manager.release_visual(handle)
            self.manager.drive_visual(self.job, handle, self.manager.update)
        self.assertEqual((self.job.directory / "result.mp4").read_bytes(), b"mp4")
        self.assertEqual(self.job.performance, {"preloaded": True})

    def test_stopping_a_waiting_worker_kills_it(self):
        with patch.object(self.manager, "visual_command", side_effect=self.command):
            handle = self.manager.start_visual(self.job, wait_for_gate=True)
        self.manager.stop_visual(handle)
        self.assertIsNotNone(handle["process"].poll())
        self.assertFalse((self.job.directory / "result.mp4").exists())

    def test_cold_render_without_preload_is_unchanged(self):
        (self.job.directory / "bark.gate.json").write_text("{}")
        with patch.object(self.manager, "visual_command", side_effect=self.command):
            self.manager.render(self.job, self.manager.update)
        self.assertEqual(self.job.performance, {"preloaded": False})


if __name__ == "__main__":
    unittest.main()
