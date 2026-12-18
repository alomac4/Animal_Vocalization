"""Benchmark real configured bark-interval inference without starting a live server.

The selected private configuration supplies reviewed model/interpreter paths, but
the job registry is replaced with a temporary directory. Existing server jobs,
credentials and runtime artifacts are never copied into the report.
"""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def source_duration_seconds(inspected: dict) -> float:
    frames = inspected.get("video_pts")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Benchmark requires a decoded video timeline")
    first, last = frames[0], frames[-1]
    start = int(first["pts"]) * Fraction(first["time_base"])
    end = int(last["pts"]) * Fraction(last["time_base"]) + Fraction(last["duration"])
    duration = float(end - start)
    if duration <= 0:
        raise ValueError("Benchmark source duration must be positive")
    return duration


def normalized_metrics(*, wall_seconds: float, duration_seconds: float,
                       frame_count: int, bark_interval_count: int | None) -> dict:
    if wall_seconds <= 0 or duration_seconds <= 0 or frame_count <= 0:
        raise ValueError("Cannot normalize incomplete benchmark measurements")
    return {
        "end_to_end_seconds_per_source_minute": wall_seconds * 60 / duration_seconds,
        "end_to_end_seconds_per_decoded_frame": wall_seconds / frame_count,
        "end_to_end_seconds_per_detected_bark_interval": (
            wall_seconds / bark_interval_count
            if isinstance(bark_interval_count, int) and bark_interval_count > 0 else None
        ),
    }


def safe_stem(index: int, source: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", source.stem).strip("-.")[:72]
    return f"{index:02d}-{stem or 'video'}"


def write_summary(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def benchmark(args: argparse.Namespace) -> dict:
    from fastapi.testclient import TestClient

    from backend.app import create_app
    from backend.audio_visual.media import inspect_media
    from backend.settings import Settings

    config_path = args.config.resolve()
    if config_path.is_symlink() or not config_path.is_file():
        raise ValueError("Expected an explicit local server configuration")
    if args.output.exists():
        raise ValueError("Output directory must be new")
    sources = [path.resolve() for path in args.source]
    if len(set(sources)) != len(sources):
        raise ValueError("Benchmark sources must be unique")
    if any(path.is_symlink() or not path.is_file() for path in sources):
        raise ValueError("Every benchmark source must be a regular local file")

    os.environ["BARK_CONFIG"] = str(config_path)
    os.environ.pop("BARK_API_TOKEN", None)
    os.environ.pop("PYTHONPATH", None)
    settings = Settings.load()
    if settings.detection_scope != "bark_intervals":
        raise ValueError("Benchmark requires the opt-in bark-interval preset")
    if not settings.audio_visual_enabled:
        raise ValueError("Benchmark requires explicit audio opt-in")
    if args.require_attribution and not settings.bark_attribution_enabled:
        raise ValueError("Benchmark was asked to require attribution, but the preset disables it")

    if args.keep_evidence:
        # Benchmark-process only: keep the private visual observations until the
        # benchmark copies them; the job is still deleted right afterwards.
        from backend.audio_visual import application
        from backend.audio_visual.bark_visual import VISUAL_NAME
        application.RETAINED_FILES = application.RETAINED_FILES | {VISUAL_NAME}

    prepared = []
    for source in sources:
        inspected = inspect_media(source, max_source_bytes=settings.max_upload_bytes)
        duration = source_duration_seconds(inspected)
        if duration > settings.max_duration_seconds:
            raise ValueError(f"Source exceeds configured duration: {source.name}")
        prepared.append((source, inspected, duration))

    args.output.mkdir(parents=True)
    report = {
        "schema_version": "bark_interval_inference_benchmark_v1",
        "configuration": {
            "file_name": config_path.name,
            "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "detection_scope": settings.detection_scope,
            "imgsz": settings.imgsz,
            "breed_imgsz": settings.breed_imgsz,
            "dog_batch": settings.dog_batch,
            "breed_batch": settings.breed_batch,
            "bark_detection_padding_seconds": settings.bark_detection_padding_seconds,
            "bark_track_presence_seconds": settings.bark_track_presence_seconds,
            "bark_attribution_enabled": settings.bark_attribution_enabled,
            # Every scalar, non-secret setting; paths and the token are omitted.
            "scalar_settings": {field.name: getattr(settings, field.name) for field in fields(settings)
                                if field.name != "token" and type(getattr(settings, field.name)) in (bool, int, float, str)},
        },
        "measurement_semantics": {
            "wall_time": "POST acceptance through completed job housekeeping; source disk read and preflight excluded",
            "per_minute": "end-to-end wall seconds divided by original presentation-clock source minutes",
            "per_frame": "end-to-end wall seconds divided by decoded frames",
            "per_bark": "end-to-end wall seconds divided by merged detected bark intervals; not individual vocal pulses",
            "cold_start": "visual and isolated audio worker processes load models for each video",
        },
        "videos": [],
        "aggregate": None,
    }
    write_summary(args.output / "summary.json", report)

    with tempfile.TemporaryDirectory(prefix="bark-interval-benchmark-") as temporary:
        isolated = replace(settings, runtime=Path(temporary) / "jobs")
        headers = {"Authorization": "Bearer " + isolated.token,
                   "Content-Type": "application/octet-stream"}
        with TestClient(create_app(isolated)) as client:
            health = client.get("/health", headers=headers)
            if health.status_code != 200 or health.json().get("detection_scope") != "bark_intervals":
                raise RuntimeError("Ephemeral benchmark API did not select bark-interval inference")
            # A long-running server loads warm workers before any upload arrives;
            # measure jobs, not that one-time startup (reported separately).
            manager = client.app.state.manager
            warm_ready = {}
            for name in ("warm_visual", "warm_audio"):
                worker = getattr(manager, name, None)
                if worker is not None:
                    began = time.perf_counter()
                    worker.wait_ready()
                    warm_ready[name] = round(time.perf_counter() - began, 3)
            report["warm_worker_startup_seconds"] = warm_ready or None
            for index, (source, inspected, duration) in enumerate(prepared, start=1):
                label = safe_stem(index, source)
                payload = source.read_bytes()
                print(json.dumps({"event": "video_started", "index": index,
                                  "file": source.name, "duration_seconds": duration}), flush=True)
                began = time.perf_counter()
                response = client.post("/jobs", content=payload, headers=headers)
                if response.status_code != 202:
                    raise RuntimeError(f"Upload rejected for {source.name}: HTTP {response.status_code}")
                job_id = response.json()["id"]
                last_state = None
                next_heartbeat = time.monotonic()
                deadline = time.monotonic() + 3 * settings.process_timeout_seconds + 300
                while True:
                    response = client.get(f"/jobs/{job_id}", headers=headers)
                    if response.status_code != 200:
                        raise RuntimeError("Benchmark job polling failed")
                    job = response.json()
                    running = client.app.state.manager.jobs[job_id].running
                    now = time.monotonic()
                    if job["status"] != last_state or now >= next_heartbeat:
                        print(json.dumps({"event": "progress", "index": index,
                                          "status": job["status"], "progress": job.get("progress"),
                                          "elapsed_seconds": round(time.perf_counter() - began, 3)}), flush=True)
                        last_state = job["status"]
                        next_heartbeat = now + 15
                    if job["status"] in ("ready", "failed") and not running:
                        break
                    if now >= deadline:
                        raise TimeoutError(f"Benchmark deadline exceeded for {source.name}")
                    time.sleep(.2)
                wall_seconds = time.perf_counter() - began
                (args.output / f"{label}.job.json").write_text(
                    json.dumps(job, indent=2, allow_nan=False) + "\n", encoding="utf-8")

                performance = job.get("performance") or {}
                bark = (job.get("audio_visual") or {}).get("bark_analysis") or {}
                bark_count = bark.get("bark_count")
                frame_count = performance.get("frames", job.get("frames"))
                result = {
                    "source_file_name": source.name,
                    "source_sha256": inspected["source_sha256"],
                    "source_bytes": inspected["source_size_bytes"],
                    "source_duration_seconds": duration,
                    "source_frame_count": inspected["video_frame_count"],
                    "status": job["status"],
                    "audio_visual_status": (job.get("audio_visual") or {}).get("status"),
                    "wall_seconds": wall_seconds,
                    "wall_to_source_ratio": wall_seconds / duration,
                    "server_processing_seconds": job.get("processing_seconds"),
                    "stage_seconds": job.get("stage_seconds"),
                    "decoded_frames": frame_count,
                    "analyzed_frames": performance.get("analyzed_frames"),
                    "skipped_detection_frames": performance.get("skipped_detection_frames"),
                    "bark_interval_count": bark_count,
                    "visual_dog_count": job.get("tracked_dog_count"),
                    "suggested_bark_interval_count": sum(
                        event.get("attribution", {}).get("suggested_dog_id") is not None
                        for event in bark.get("events", []) if isinstance(event, dict)
                    ),
                    "visual_worker_performance": performance,
                    "normalized": None,
                    "processed_video": None,
                }
                if (job["status"] == "ready"
                        and (job.get("audio_visual") or {}).get("status") == "ready"):
                    result["normalized"] = normalized_metrics(
                        wall_seconds=wall_seconds, duration_seconds=duration,
                        frame_count=frame_count, bark_interval_count=bark_count)
                    video = client.get(f"/jobs/{job_id}/video", headers=headers)
                    if video.status_code != 200:
                        raise RuntimeError("Processed video download failed")
                    video_path = args.output / f"{label}.processed.mp4"
                    video_path.write_bytes(video.content)
                    result["processed_video"] = {
                        "file_name": video_path.name,
                        "bytes": len(video.content),
                        "sha256": hashlib.sha256(video.content).hexdigest(),
                    }
                    for kind, route in (job.get("audio_visual") or {}).get("exports", {}).items():
                        exported = client.get(route, headers=headers)
                        if exported.status_code != 200:
                            raise RuntimeError(f"Audio-visual {kind} export download failed")
                        (args.output / f"{label}.events.{kind}").write_bytes(exported.content)
                if args.keep_evidence:
                    # Private per-frame dog boxes for offline attribution research;
                    # copied into the (new, local) benchmark output only.
                    from backend.audio_visual.bark_visual import VISUAL_NAME
                    evidence = client.app.state.manager.jobs[job_id].directory / VISUAL_NAME
                    if evidence.is_file():
                        (args.output / f"{label}.{VISUAL_NAME}").write_bytes(evidence.read_bytes())
                report["videos"].append(result)
                write_summary(args.output / "summary.json", report)
                deleted =client.delete(f"/jobs/{job_id}", headers=headers)
                if deleted.status_code != 204:
                    raise RuntimeError("Ephemeral benchmark job cleanup failed")
                print(json.dumps({"event": "video_finished", "index": index,
                                  "status": result["status"], "wall_seconds": wall_seconds,
                                  "bark_intervals": bark_count}), flush=True)

        if any(isolated.runtime.iterdir()):
            raise RuntimeError("Ephemeral benchmark runtime was not cleaned")

    successful = [item for item in report["videos"]
                  if item["status"] == "ready" and item["audio_visual_status"] == "ready"]
    if successful:
        wall = sum(item["wall_seconds"] for item in successful)
        duration = sum(item["source_duration_seconds"] for item in successful)
        frames = sum(item["decoded_frames"] for item in successful)
        bark_counts = [item["bark_interval_count"] for item in successful]
        barks = sum(value for value in bark_counts if isinstance(value, int))
        report["aggregate"] = {
            "video_count": len(successful),
            "wall_seconds": wall,
            "source_duration_seconds": duration,
            "decoded_frames": frames,
            "bark_interval_count": barks,
            "normalized": normalized_metrics(
                wall_seconds=wall, duration_seconds=duration, frame_count=frames,
                bark_interval_count=barks),
        }
    write_summary(args.output / "summary.json", report)
    if len(successful) != len(report["videos"]):
        raise RuntimeError("One or more real inference jobs did not complete successfully")
    print(json.dumps({"event": "benchmark_finished", "aggregate": report["aggregate"]}), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-attribution", action="store_true",
                        help="Fail unless the preset enables experimental bark matching.")
    parser.add_argument("--keep-evidence", action="store_true",
                        help="Copy each job's private per-frame visual observations into the output.")
    args = parser.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()
