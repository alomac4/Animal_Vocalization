"""Bounded single-worker jobs and temporary-file lifecycle. No database."""
from __future__ import annotations

import json
import logging
import queue
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .settings import Settings

LOG = logging.getLogger(__name__)


class CapacityError(Exception):
    pass


@dataclass
class Job:
    id: str
    directory: Path
    status: str = "uploading"
    progress: float | None = None
    error: str | None = None
    detection_count: int = 0
    breed_crop_count: int = 0
    breed_labeled_count: int = 0
    tracked_dog_count: int = 0
    breed_labeled_track_count: int = 0
    consensus_labeled_count: int = 0
    rendered_frames: int = 0
    frames: int = 0
    performance: dict | None = None
    dog_statistics: list[dict] = field(default_factory=list)
    distance_estimation: dict | None = None
    expires_at: float | None = None
    created_at: float = field(default_factory=time.time)
    cancel: threading.Event = field(default_factory=threading.Event)
    readers: int = 0
    running: bool = False
    audio_visual: dict | None = None
    source_sha256: str | None = None

    def payload(self) -> dict:
        payload = {"id": self.id, "status": self.status, "progress": self.progress,
                "error": self.error, "detection_count": self.detection_count,
                "breed_crop_count": self.breed_crop_count, "breed_labeled_count": self.breed_labeled_count,
                "tracked_dog_count": self.tracked_dog_count, "breed_labeled_track_count": self.breed_labeled_track_count,
                "consensus_labeled_count": self.consensus_labeled_count, "rendered_frames": self.rendered_frames,
                "frames": self.frames, "expires_at": self.expires_at, "performance": self.performance,
                "dog_statistics": self.dog_statistics,
                "distance_estimation": self.distance_estimation,
                "video_path": f"/jobs/{self.id}/video" if self.status == "ready" else None}
        if self.audio_visual is not None:
            payload["audio_visual"] = self.audio_visual
        return payload


class JobManager:
    def __init__(self, settings: Settings, renderer: Callable | None = None, audio_visual_processor=None):
        self.settings = settings
        self.renderer = renderer or self.render
        self.audio_visual_processor = audio_visual_processor
        self.lock = threading.RLock()
        self.jobs: dict[str, Job] = {}
        self.stop = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bark-inference")
        settings.runtime.mkdir(parents=True, exist_ok=True)
        # Only the dedicated job root is cleared; no checkpoints or user files.
        for child in settings.runtime.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
        self.reaper = threading.Thread(target=self.cleanup_loop, daemon=True)
        self.reaper.start()

    def reserve(self) -> Job:
        with self.lock:
            self.cleanup()
            if len(self.jobs) >= self.settings.max_jobs:
                raise CapacityError("The PC is busy. Finish or clear another video first.")
            job_id = uuid.uuid4().hex
            directory = self.settings.runtime / job_id
            directory.mkdir()
            job = Job(job_id, directory)
            if self.settings.audio_visual_enabled:
                from .audio_visual.application import public_status
                job.audio_visual = public_status("pending", job.id)
            self.jobs[job_id] = job
            return job

    def update(self, job: Job, **values) -> None:
        with self.lock:
            for name, value in values.items():
                setattr(job, name, value)

    def submit(self, job: Job) -> None:
        with self.lock:
            if job.cancel.is_set():
                self.remove_if_safe(job)
                raise RuntimeError("Upload cancelled")
            job.status = "queued"
            self.executor.submit(self.run, job)

    def run(self, job: Job) -> None:
        with self.lock:
            if job.cancel.is_set():
                self.remove_if_safe(job)
                return
            job.running = True
        try:
            self.update(job, status="validating")
            if self.settings.audio_visual_enabled and job.source_sha256 is None:
                from .audio_visual.application import uploaded_digest
                job.source_sha256 = uploaded_digest(job.directory / "input.video",
                    max_bytes=self.settings.max_upload_bytes, cancel=job.cancel)
            self.renderer(job, self.update)
            if not job.cancel.is_set():
                if not (job.directory / "result.mp4").is_file():
                    raise RuntimeError("Renderer produced no video")
                if self.settings.audio_visual_enabled:
                    self.run_audio_visual(job)
                if job.cancel.is_set():
                    return
                self.update(job, status="ready", progress=1.0,
                            expires_at=time.time() + self.settings.retention_seconds)
        except Exception as exc:
            LOG.warning("Job %s failed: %s", job.id, exc)
            self.update(job, status="failed", error=str(exc)[:240], progress=None,
                        expires_at=time.time() + self.settings.retention_seconds)
        finally:
            with self.lock:
                job.running = False
                # The optional feature retains only approved sidecars under this same TTL.
                retained = {"result.mp4"}
                if self.settings.audio_visual_enabled and job.audio_visual and job.audio_visual["status"] == "ready":
                    from .audio_visual.application import RETAINED_FILES
                    retained.update(RETAINED_FILES)
                for file in job.directory.glob("*"):
                    if file.name not in retained or job.status != "ready":
                        if file.is_dir() and not file.is_symlink():
                            shutil.rmtree(file, ignore_errors=True)
                        else:
                            file.unlink(missing_ok=True)
                self.remove_if_safe(job)

    def run_audio_visual(self, job: Job) -> None:
        from .audio_visual.application import analyze_upload, public_status, publish_exports
        timed_out = threading.Event()
        class Cancellation:
            def is_set(self):
                return job.cancel.is_set() or timed_out.is_set()
        cancel = Cancellation()
        timer = threading.Timer(self.settings.process_timeout_seconds, timed_out.set)
        timer.daemon = True
        timer.start()
        self.update(job, audio_visual=public_status("processing", job.id))
        try:
            if self.audio_visual_processor is not None:
                result = self.audio_visual_processor(job.directory / "input.video", self.settings.audio_visual_config, cancel)
            elif self.settings.audio_visual_python is not None:
                from .audio_visual.worker_runtime import analyze_in_subprocess
                result = analyze_in_subprocess(job.directory / "input.video", self.settings.audio_visual_config,
                    self.settings.audio_visual_python, cancel, timeout=self.settings.process_timeout_seconds)
            else:
                result = analyze_upload(job.directory / "input.video", self.settings.audio_visual_config, cancel)
            published = publish_exports(job.directory / "input.video", job.directory, result,
                expected_source_sha256=job.source_sha256, max_source_bytes=self.settings.max_upload_bytes,
                cancel=cancel, attribution_enabled=self.settings.bark_attribution_enabled,
                dog_statistics=job.dog_statistics)
            if not job.cancel.is_set():
                self.update(job, audio_visual=public_status("ready", job.id,
                    event_count=published['event_count'], bark_analysis=published['bark_analysis']))
        except Exception as exc:
            if not job.cancel.is_set():
                # Never expose arbitrary model/tool/config exception messages or paths.
                LOG.warning("Audio-visual stage failed for job %s (%s)", job.id, type(exc).__name__)
                self.update(job, audio_visual=public_status("failed", job.id))
        finally:
            timer.cancel()

    def delete(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                return False
            job.cancel.set()
            # The upload request owns input files until its streaming body ends.
            if job.status == "uploading":
                return True
            self.remove_if_safe(job)
            return True

    def remove_if_safe(self, job: Job) -> None:
        if job.cancel.is_set() and not job.running and not job.readers:
            shutil.rmtree(job.directory, ignore_errors=True)
            self.jobs.pop(job.id, None)

    def cleanup(self) -> None:
        with self.lock:
            for job in list(self.jobs.values()):
                if (job.expires_at and job.expires_at <= time.time()) or time.time() - job.created_at > max(3600, self.settings.process_timeout_seconds + 600):
                    job.cancel.set()
                if job.status != "uploading":
                    self.remove_if_safe(job)

    def cleanup_loop(self) -> None:
        while not self.stop.wait(15):
            self.cleanup()

    def close(self) -> None:
        self.stop.set()
        with self.lock:
            for job in self.jobs.values():
                job.cancel.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        for job in list(self.jobs.values()):
            shutil.rmtree(job.directory, ignore_errors=True)
        self.jobs.clear()

    def render(self, job: Job, update: Callable) -> None:
        import imageio_ffmpeg

        if not self.settings.breed_weights or not self.settings.breed_weights.is_file():
            raise RuntimeError("Breed checkpoint missing. Run backend/configure.py before processing.")
        command = [str(self.settings.inference_python), str(Path(__file__).with_name("worker.py")),
                   "--input", str(job.directory / "input.video"), "--output", str(job.directory / "result.mp4"),
                   "--weights", str(self.settings.weights), "--ffmpeg", imageio_ffmpeg.get_ffmpeg_exe(),
                   "--max-duration", str(self.settings.max_duration_seconds),
                   "--device", self.settings.device, "--imgsz", str(self.settings.imgsz),
                   "--breed-weights", str(self.settings.breed_weights), "--breed-conf", str(self.settings.breed_conf),
                   "--breed-imgsz", str(self.settings.breed_imgsz), "--breed-batch", str(self.settings.breed_batch),
                   "--crop-upscale", str(self.settings.crop_upscale), "--half" if self.settings.half else "--no-half",
                   "--dog-conf", str(self.settings.dog_conf),
                   "--track-high-conf", str(self.settings.track_high_conf),
                   "--track-new-conf", str(self.settings.track_new_conf),
                   "--track-min-hits", str(self.settings.track_min_hits),
                   "--track-buffer-seconds", str(self.settings.track_buffer_seconds),
                   "--track-link-seconds", str(self.settings.track_link_seconds),
                   "--track-reconnect-seconds", str(self.settings.track_reconnect_seconds),
                   "--track-presence-seconds", str(self.settings.track_presence_seconds),
                   "--track-presence-ratio", str(self.settings.track_presence_ratio),
                   "--track-clip-presence-ratio", str(self.settings.track_clip_presence_ratio),
                   "--tracker-backend", self.settings.tracker_backend,
                   "--distance-enabled" if self.settings.distance_enabled else "--no-distance-enabled",
                   "--distance-focal-mm", str(self.settings.distance_focal_mm),
                   "--distance-dog-extent-m", str(self.settings.distance_dog_extent_m),
                   "--distance-backend", self.settings.distance_backend,
                   "--depth-python", str(self.settings.depth_python),
                   "--depth-weights", str(self.settings.depth_weights),
                   "--dog-batch", str(self.settings.dog_batch),
                   "--upscaler-batch", str(self.settings.upscaler_batch)]
        import os
        if self.settings.bark_attribution_enabled:
            from .audio_visual.bark_visual import VISUAL_NAME
            command.extend(["--bark-observations",str(job.directory/VISUAL_NAME),
                            "--bark-source-sha256",job.source_sha256])
        if self.settings.upscaler_weights:
            command.extend(["--upscaler-weights", str(self.settings.upscaler_weights),
                            "--upscaler-tile", str(self.settings.upscaler_tile)])
        env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   PYTHONIOENCODING="utf-8", YOLO_CONFIG_DIR=str(job.directory / "yolo-settings"))
        events: queue.Queue = queue.Queue()
        with (job.directory / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log,
                                       text=True, encoding="utf-8", env=env)
            reader = threading.Thread(target=lambda: self.read_events(process, events), daemon=True)
            reader.start()
            deadline = time.monotonic() + self.settings.process_timeout_seconds
            failure = None
            try:
                while True:
                    if job.cancel.is_set() or time.monotonic() > deadline:
                        self.kill_process_tree(process)
                        raise RuntimeError("Processing cancelled or timed out. Try a shorter clip.")
                    try:
                        event = events.get(timeout=0.2)
                        if event is None:
                            break
                        if "error" in event:
                            failure = event["error"]
                        else:
                            update(job, **{key: event[key] for key in
                                           ("status", "progress", "frames", "detection_count",
                                             "breed_crop_count", "breed_labeled_count", "performance",
                                             "tracked_dog_count", "breed_labeled_track_count",
                                               "consensus_labeled_count", "rendered_frames", "dog_statistics", "distance_estimation") if key in event})
                    except queue.Empty:
                        if process.poll() is not None and not reader.is_alive():
                            break
                process.wait(timeout=10)
                if process.returncode:
                    raise RuntimeError(failure or "Video processing failed. Try another MP4 or MOV clip.")
            finally:
                if process.poll() is None:
                    self.kill_process_tree(process)
                    process.wait()
                reader.join(timeout=2)
                if process.stdout:
                    process.stdout.close()

    @staticmethod
    def kill_process_tree(process) -> None:
        import os
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        else:
            process.kill()

    @staticmethod
    def read_events(process, events: queue.Queue) -> None:
        try:
            for line in process.stdout:
                try:
                    events.put(json.loads(line))
                except json.JSONDecodeError:
                    pass
        finally:
            events.put(None)
