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
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .settings import Settings

LOG = logging.getLogger(__name__)


class CapacityError(Exception):
    pass


@dataclass(frozen=True)
class BarkGateOutcome:
    """Phase-1 audio result that selected the frames for bark-interval detection."""
    result: tuple | None
    interval_count: int = 0
    # Matching only runs on clips it accepts (bark proposals ready, <=30 s, or
    # longer when the opt-in pulse-motion hypotheses are configured).
    matching_eligible: bool = False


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
    detection_scope: str = "full_clip"
    processing_seconds: float | None = None
    # Wall seconds per server stage (hashing, audio gate, visual worker, matching,
    # publication). Diagnostic only; never an accuracy or attribution signal.
    stage_seconds: dict | None = None

    def payload(self) -> dict:
        payload = {"id": self.id, "status": self.status, "progress": self.progress,
                "detection_scope": self.detection_scope,
                "error": self.error, "detection_count": self.detection_count,
                "breed_crop_count": self.breed_crop_count, "breed_labeled_count": self.breed_labeled_count,
                "tracked_dog_count": self.tracked_dog_count, "breed_labeled_track_count": self.breed_labeled_track_count,
                "consensus_labeled_count": self.consensus_labeled_count, "rendered_frames": self.rendered_frames,
                "frames": self.frames, "expires_at": self.expires_at, "performance": self.performance,
                "processing_seconds": self.processing_seconds,
                "stage_seconds": self.stage_seconds,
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
        # Opt-in persistent workers (settings.warm_workers); None means cold processes.
        self.warm_audio = None
        self.warm_visual = None
        settings.runtime.mkdir(parents=True, exist_ok=True)
        # Only the dedicated job root is cleared; no checkpoints or user files.
        for child in settings.runtime.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
        self.reaper = threading.Thread(target=self.cleanup_loop, daemon=True)
        self.reaper.start()
        if settings.warm_workers:
            self.start_warm_workers()

    def start_warm_workers(self) -> None:
        """Opt-in: spawn persistent visual/audio workers that load models now.

        Injected renderers/processors (tests, research seams) never get warm
        workers. A worker that cannot be configured leaves the cold path in place.
        """
        import os
        from .warm_workers import WarmWorker
        logs = self.settings.runtime.parent
        if self.renderer == self.render:
            try:
                command = self.visual_command(None) + ["--serve"]
                (logs / "warm-visual-worker.log").write_text("", encoding="utf-8")
                self.warm_visual = WarmWorker("visual", command, log_path=logs / "warm-visual-worker.log",
                    env=self.visual_environment(logs / "warm-yolo-settings"))
                self.warm_visual.start()
            except Exception as exc:
                LOG.warning("Warm visual worker unavailable (%s); using cold workers", type(exc).__name__)
                self.warm_visual = None
        if (self.settings.audio_visual_enabled and self.settings.audio_visual_python is not None
                and self.audio_visual_processor is None):
            try:
                from .audio_visual.worker_runtime import WORKER_SCRIPT, child_environment
                command = [str(self.settings.audio_visual_python), "-I", str(WORKER_SCRIPT),
                           "--serve", "--config", str(Path(self.settings.audio_visual_config).absolute())]
                options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                           else {"start_new_session": True})
                (logs / "warm-audio-worker.log").write_text("", encoding="utf-8")
                self.warm_audio = WarmWorker("audio", command, env=child_environment(),
                    log_path=logs / "warm-audio-worker.log", popen_options=options)
                self.warm_audio.start()
            except Exception as exc:
                LOG.warning("Warm audio worker unavailable (%s); using cold workers", type(exc).__name__)
                self.warm_audio = None

    def reserve(self) -> Job:
        with self.lock:
            self.cleanup()
            if len(self.jobs) >= self.settings.max_jobs:
                raise CapacityError("The PC is busy. Finish or clear another video first.")
            job_id = uuid.uuid4().hex
            directory = self.settings.runtime / job_id
            directory.mkdir()
            job = Job(job_id, directory, detection_scope=self.settings.detection_scope)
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
        processing_started = time.perf_counter()
        stages: dict = {}

        def finish_stage(name: str, started: float) -> None:
            stages[name] = round(time.perf_counter() - started, 4)

        with self.lock:
            if job.cancel.is_set():
                self.remove_if_safe(job)
                return
            job.running = True
        try:
            self.update(job, status="validating")
            if self.settings.audio_visual_enabled and job.source_sha256 is None:
                from .audio_visual.application import uploaded_digest
                started = time.perf_counter()
                job.source_sha256 = uploaded_digest(job.directory / "input.video",
                    max_bytes=self.settings.max_upload_bytes, cancel=job.cancel)
                finish_stage("source_hash", started)
            gate = None
            preloaded = None
            if self.settings.detection_scope == "bark_intervals":
                # Opt-in: the cold visual worker loads and warms its models while
                # the audio gate runs; it reads the gate only after "go".
                if (self.settings.preload_visual_models and self.warm_visual is None
                        and self.renderer == self.render):
                    preloaded = self.start_visual(job, wait_for_gate=True)
                try:
                    # Audio first: bark proposals choose the only frames the GPU sees.
                    started = time.perf_counter()
                    gate = self.prepare_bark_gate(job)
                    finish_stage("audio_gate", started)
                except BaseException:
                    if preloaded is not None:
                        self.stop_visual(preloaded)
                    raise
                if job.cancel.is_set():
                    if preloaded is not None:
                        self.stop_visual(preloaded)
                    return
            started = time.perf_counter()
            if preloaded is not None:
                self.release_visual(preloaded)
                self.drive_visual(job, preloaded, self.update)
            else:
                self.renderer(job, self.update)
            finish_stage("visual", started)
            if not job.cancel.is_set():
                if not (job.directory / "result.mp4").is_file():
                    raise RuntimeError("Renderer produced no video")
                if self.settings.audio_visual_enabled:
                    started = time.perf_counter()
                    self.run_audio_visual(job, gate, stages)
                    finish_stage("audio_visual", started)
                if job.cancel.is_set():
                    return
                finish_stage("total", processing_started)
                self.update(job, status="ready", progress=1.0,
                            processing_seconds=round(time.perf_counter() - processing_started, 4),
                            stage_seconds=stages,
                            expires_at=time.time() + self.settings.retention_seconds)
        except Exception as exc:
            LOG.warning("Job %s failed: %s", job.id, exc)
            finish_stage("total", processing_started)
            self.update(job, status="failed", error=str(exc)[:240], progress=None,
                        processing_seconds=round(time.perf_counter() - processing_started, 4),
                        stage_seconds=stages,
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

    @contextmanager
    def audio_deadline(self, job: Job):
        """Cooperative per-stage audio deadline that never cancels the job itself."""
        timed_out = threading.Event()

        class Cancellation:
            def is_set(self):
                return job.cancel.is_set() or timed_out.is_set()

        timer = threading.Timer(self.settings.process_timeout_seconds, timed_out.set)
        timer.daemon = True
        timer.start()
        try:
            yield Cancellation()
        finally:
            timer.cancel()

    def analyze_audio(self, job: Job, cancel, *, matching: bool, prior=None):
        """``prior`` (the phase-1 result) lets matching skip re-scoring the audio."""
        source = job.directory / "input.video"
        if self.audio_visual_processor is not None:
            # Injected processors are research/test seams; they own any matching.
            return self.audio_visual_processor(source, self.settings.audio_visual_config, cancel)
        if self.settings.audio_visual_python is not None:
            from .audio_visual.worker_runtime import analyze_in_subprocess
            return analyze_in_subprocess(source, self.settings.audio_visual_config,
                self.settings.audio_visual_python, cancel, timeout=self.settings.process_timeout_seconds,
                matching=matching, prior=prior, warm_worker=self.warm_audio)
        from .audio_visual.application import analyze_upload
        return analyze_upload(source, self.settings.audio_visual_config, cancel, matching=matching,
                              prior=prior)

    def prepare_bark_gate(self, job: Job) -> BarkGateOutcome | None:
        """Phase 1: bark proposals -> private original-frame gate for the visual worker.

        Any proposal failure selects no frames: the video still renders, without
        boxes, and the audio result later reports failure. Never full-clip fallback.
        """
        from .audio_visual.application import bark_gate_for_result, public_status
        from .audio_visual.bark_attribution import matching_duration_limit
        from .audio_visual.export import write_json_new
        from .detection_gate import GATE_NAME, unavailable_gate
        self.update(job, audio_visual=public_status("processing", job.id))
        outcome = BarkGateOutcome(None)
        gate = None
        with self.audio_deadline(job) as cancel:
            try:
                result = self.analyze_audio(job, cancel, matching=False)
                gate, bark = bark_gate_for_result(job.directory / "input.video", result,
                    expected_source_sha256=job.source_sha256, max_source_bytes=self.settings.max_upload_bytes,
                    padding_seconds=self.settings.bark_detection_padding_seconds, cancel=cancel)
                duration = bark.get("analyzed_duration_seconds")
                outcome = BarkGateOutcome(result, gate["bark_interval_count"],
                    bark.get("status") == "ready" and gate["bark_interval_count"] > 0
                    and duration is not None
                    and duration <= matching_duration_limit(self.settings.audio_visual_config))
            except Exception as exc:
                if job.cancel.is_set():
                    return None
                LOG.warning("Bark proposal stage failed for job %s (%s)", job.id, type(exc).__name__)
                gate = None
        write_json_new(job.directory / GATE_NAME, gate or unavailable_gate())
        return outcome

    def run_audio_visual(self, job: Job, gate: BarkGateOutcome | None = None,
                         stages: dict | None = None) -> None:
        from .audio_visual.application import public_status, publish_exports
        stages = {} if stages is None else stages
        self.update(job, audio_visual=public_status("processing", job.id))
        with self.audio_deadline(job) as cancel:
            try:
                started = time.perf_counter()
                if gate is None:
                    result = self.analyze_audio(job, cancel, matching=True)
                    stages["audio_analysis"] = round(time.perf_counter() - started, 4)
                elif gate.result is None:
                    raise RuntimeError("Bark proposal stage failed")
                elif self.settings.bark_attribution_enabled and gate.matching_eligible:
                    result = gate.result
                    try:
                        matched = self.analyze_audio(job, cancel, matching=True, prior=gate.result)
                        # Boxes were gated on phase-1 intervals; never publish
                        # matches computed on different bark proposals.
                        if matched[2] == gate.result[2]:
                            result = matched
                        else:
                            LOG.warning("Bark proposals changed between phases for job %s", job.id)
                    except Exception as exc:
                        if cancel.is_set():
                            raise
                        # Optional matching failure keeps the phase-1 bark times.
                        LOG.warning("Bark matching failed for job %s (%s)", job.id, type(exc).__name__)
                    stages["audio_matching"] = round(time.perf_counter() - started, 4)
                else:
                    result = gate.result
                started = time.perf_counter()
                published = publish_exports(job.directory / "input.video", job.directory, result,
                    expected_source_sha256=job.source_sha256, max_source_bytes=self.settings.max_upload_bytes,
                    cancel=cancel, attribution_enabled=self.settings.bark_attribution_enabled,
                    dog_statistics=job.dog_statistics)
                stages["audio_publish"] = round(time.perf_counter() - started, 4)
                if not job.cancel.is_set():
                    self.update(job, audio_visual=public_status("ready", job.id,
                        event_count=published['event_count'], bark_analysis=published['bark_analysis']))
            except Exception as exc:
                if not job.cancel.is_set():
                    # Never expose arbitrary model/tool/config exception messages or paths.
                    LOG.warning("Audio-visual stage failed for job %s (%s)", job.id, type(exc).__name__)
                    self.update(job, audio_visual=public_status("failed", job.id))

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
        for worker in (self.warm_visual, self.warm_audio):
            if worker is not None:
                worker.close()
        for job in list(self.jobs.values()):
            shutil.rmtree(job.directory, ignore_errors=True)
        self.jobs.clear()

    VISUAL_EVENT_KEYS = ("status", "progress", "frames", "detection_count",
                         "breed_crop_count", "breed_labeled_count", "performance",
                         "tracked_dog_count", "breed_labeled_track_count",
                         "consensus_labeled_count", "rendered_frames", "dog_statistics", "distance_estimation")

    def visual_command(self, job: Job | None) -> list[str]:
        """Visual worker argv; ``job=None`` gives the model-only warm-worker template."""
        import imageio_ffmpeg

        if not self.settings.breed_weights or not self.settings.breed_weights.is_file():
            raise RuntimeError("Breed checkpoint missing. Run backend/configure.py before processing.")
        command = [str(self.settings.inference_python), str(Path(__file__).with_name("worker.py"))]
        if job is not None:
            command += ["--input", str(job.directory / "input.video"), "--output", str(job.directory / "result.mp4")]
        command += ["--weights", str(self.settings.weights), "--ffmpeg", imageio_ffmpeg.get_ffmpeg_exe(),
                   "--video-encoder", self.settings.video_encoder,
                   "--detect-stride-frames", str(self.settings.detect_stride_frames),
                   "--render-threads", str(self.settings.render_threads),
                   "--max-duration", str(self.settings.max_duration_seconds),
                   "--device", self.settings.device, "--imgsz", str(self.settings.imgsz),
                   "--breed-weights", str(self.settings.breed_weights), "--breed-conf", str(self.settings.breed_conf),
                   "--breed-imgsz", str(self.settings.breed_imgsz), "--breed-batch", str(self.settings.breed_batch),
                   "--breed-stride-frames",str(self.settings.breed_stride_frames),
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
        if self.settings.upscaler_weights:
            command.extend(["--upscaler-weights", str(self.settings.upscaler_weights),
                            "--upscaler-tile", str(self.settings.upscaler_tile)])
        if job is None:
            return command
        if self.settings.bark_attribution_enabled:
            from .audio_visual.bark_visual import VISUAL_NAME
            command.extend(["--bark-observations",str(job.directory/VISUAL_NAME)])
        if self.settings.bark_attribution_enabled or self.settings.detection_scope == "bark_intervals":
            command.extend(["--bark-source-sha256", job.source_sha256])
        if self.settings.detection_scope == "bark_intervals":
            from .detection_gate import GATE_NAME
            command.extend(["--detect-ranges", str(job.directory / GATE_NAME),
                            "--bark-track-presence-seconds", str(self.settings.bark_track_presence_seconds)])
        return command

    @staticmethod
    def visual_environment(yolo_settings: Path) -> dict:
        import os
        # YOLO_AUTOINSTALL=false: Ultralytics must never pip-install packages at
        # runtime (for example when loading a TensorRT engine).
        return dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                    PYTHONIOENCODING="utf-8", YOLO_CONFIG_DIR=str(yolo_settings),
                    YOLO_AUTOINSTALL="false")

    def apply_visual_event(self, job: Job, event: dict, update: Callable) -> None:
        update(job, **{key: event[key] for key in self.VISUAL_EVENT_KEYS if key in event})

    def start_visual(self, job: Job, *, wait_for_gate: bool = False) -> dict:
        """Spawn a cold visual worker. ``wait_for_gate`` preloads its models while
        the audio gate is still being computed; ``release_visual`` lets it start."""
        command = self.visual_command(job)
        if wait_for_gate:
            command.append("--wait-for-gate")
        events: queue.Queue = queue.Queue()
        log = (job.directory / "worker.log").open("w", encoding="utf-8")
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log,
                                       stdin=subprocess.PIPE if wait_for_gate else None,
                                       text=True, encoding="utf-8",
                                       env=self.visual_environment(job.directory / "yolo-settings"))
        except BaseException:
            log.close()
            raise
        reader = threading.Thread(target=lambda: self.read_events(process, events), daemon=True)
        reader.start()
        return {"process": process, "events": events, "reader": reader, "log": log,
                "deadline": time.monotonic() + self.settings.process_timeout_seconds}

    @staticmethod
    def release_visual(handle: dict) -> None:
        process = handle["process"]
        try:
            process.stdin.write("go\n")
            process.stdin.flush()
            process.stdin.close()
        except (OSError, ValueError):
            pass  # A worker that already exited reports its own failure.

    def stop_visual(self, handle: dict) -> None:
        process = handle["process"]
        try:
            if process.poll() is None:
                self.kill_process_tree(process)
                process.wait()
            handle["reader"].join(timeout=2)
            for stream in (process.stdin, process.stdout):
                if stream:
                    try:
                        stream.close()
                    except OSError:
                        pass
        finally:
            handle["log"].close()

    def drive_visual(self, job: Job, handle: dict, update: Callable) -> None:
        process, events, reader = handle["process"], handle["events"], handle["reader"]
        failure = None
        try:
            while True:
                if job.cancel.is_set() or time.monotonic() > handle["deadline"]:
                    self.kill_process_tree(process)
                    raise RuntimeError("Processing cancelled or timed out. Try a shorter clip.")
                try:
                    event = events.get(timeout=0.2)
                    if event is None:
                        break
                    if "error" in event:
                        failure = event["error"]
                    else:
                        self.apply_visual_event(job, event, update)
                except queue.Empty:
                    if process.poll() is not None and not reader.is_alive():
                        break
            process.wait(timeout=10)
            if process.returncode:
                raise RuntimeError(failure or "Video processing failed. Try another MP4 or MOV clip.")
        finally:
            self.stop_visual(handle)

    def render(self, job: Job, update: Callable) -> None:
        if self.warm_visual is not None:
            return self.render_warm(job, update)
        self.drive_visual(job, self.start_visual(job), update)

    def render_warm(self, job: Job, update: Callable) -> None:
        """Same argv, handled by the already-loaded warm visual worker."""
        from .warm_workers import WarmWorkerCancelled, WarmWorkerError
        argv = self.visual_command(job)[2:]
        failure = None

        def on_event(event):
            nonlocal failure
            if "error" in event:
                failure = event["error"]
            else:
                self.apply_visual_event(job, event, update)

        try:
            done = self.warm_visual.submit(argv, cancel=job.cancel, on_event=on_event,
                                           deadline=time.monotonic() + self.settings.process_timeout_seconds)
        except WarmWorkerCancelled as exc:
            raise RuntimeError("Processing cancelled or timed out. Try a shorter clip.") from exc
        except WarmWorkerError as exc:
            raise RuntimeError("Video processing failed. Try another MP4 or MOV clip.") from exc
        if done.get("ok") is not True:
            raise RuntimeError(failure or "Video processing failed. Try another MP4 or MOV clip.")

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
