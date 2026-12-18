"""Authenticated raw-video upload API. Bind to localhost behind private VPN HTTPS."""
from __future__ import annotations

import asyncio
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.responses import FileResponse, Response

from .jobs import CapacityError, JobManager
from .settings import Settings
from .distance import DistancePreset
from .depth_distance import metadata as depth_metadata


DESKTOP_UI = Path(__file__).with_name("desktop_ui")


class LeasedVideoResponse(FileResponse):
    """Release a job file lease even if the client disconnects mid-download."""
    def __init__(self, *args, release, **kwargs):
        super().__init__(*args, **kwargs)
        self.release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.release()


def create_app(settings: Settings | None = None, renderer=None, audio_visual_processor=None) -> FastAPI:
    config = settings or Settings.load()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.manager = JobManager(config, renderer, audio_visual_processor)
        try:
            yield
        finally:
            await asyncio.to_thread(app.state.manager.close)

    app = FastAPI(title="BARK private video inference", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    async def authenticate(request: Request) -> None:
        provided = request.headers.get("authorization", "")
        expected = f"Bearer {config.token}"
        if not secrets.compare_digest(provided.encode(), expected.encode()):
            raise HTTPException(401, "Incorrect API token", headers={"WWW-Authenticate": "Bearer"})

    @app.middleware("http")
    async def no_cache(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; connect-src 'self'; "
            "img-src 'self' data:; media-src 'self' blob:; object-src 'none'; "
            "script-src 'self'; style-src 'self'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/ui", include_in_schema=False)
    def desktop_ui():
        """Serve the buildless local client; authentication happens in its API calls."""
        return FileResponse(DESKTOP_UI / "index.html", media_type="text/html")

    @app.get("/ui/styles.css", include_in_schema=False)
    def desktop_ui_styles():
        return FileResponse(DESKTOP_UI / "styles.css", media_type="text/css")

    @app.get("/ui/app.js", include_in_schema=False)
    def desktop_ui_script():
        return FileResponse(DESKTOP_UI / "app.js", media_type="text/javascript")

    @app.get("/health", dependencies=[Depends(authenticate)])
    def health():
        return {"status": "ok", "model": config.model_label, "device": config.device,
                "imgsz": config.imgsz,
                "pipeline": "dog_boxes_then_breed_crops",
                "detection_scope": config.detection_scope,
                "audio_visual_enabled": config.audio_visual_enabled,
                "bark_attribution_enabled": config.bark_attribution_enabled,
                "distance_enabled": config.distance_enabled,
                "bark_detection_padding_seconds": (config.bark_detection_padding_seconds
                                                   if config.detection_scope == "bark_intervals" else None),
                "tracking": ("confirmed_motion_color_hungarian" if config.tracker_backend == "motion_color"
                             else f"confirmed_{config.tracker_backend}_sequential"),
                "tracker_backend": config.tracker_backend,
                "temporal_motion": "observation_centric_kalman" if config.tracker_backend == "ocsort" else None,
                "track_buffer_seconds": config.track_buffer_seconds,
                "dog_conf": config.dog_conf, "track_high_conf": config.track_high_conf,
                "track_new_conf": config.track_new_conf, "track_min_hits": config.track_min_hits,
                "breed_consensus": "clip_majority_non_unknown", "render_passes": 2,
                "video_labels": "dog_id_and_estimated_distance" if config.distance_enabled else "dog_id_only", "dog_statistics": True,
                "distance_estimation": ((depth_metadata() if config.distance_backend == "depth_pro" else
                                         DistancePreset(config.distance_focal_mm, config.distance_dog_extent_m).metadata())
                                        if config.distance_enabled else None),
                "distance_backend": config.distance_backend,
                "depth_weights_available": config.depth_weights.is_file(),
                "depth_python_available": config.depth_python.is_file(),
                "tracklet_linking": "conservative_motion_color",
                "track_link_seconds": config.track_link_seconds,
                "identity_recovery": "appearance_gallery_mutual_best_v2",
                "track_reconnect_seconds": config.track_reconnect_seconds,
                "track_presence_seconds": config.track_presence_seconds,
                "track_presence_ratio": config.track_presence_ratio,
                "track_clip_presence_ratio": config.track_clip_presence_ratio,
                "dog_batch": config.dog_batch, "decode_prefetch": True,
                "upscaler_batch": config.upscaler_batch,
                "upscaler_assembly": "gpu_core_stitch_v1" if config.upscaler_weights else None,
                "breed_enabled": config.breed_weights is not None,
                "breed_conf": config.breed_conf,
                "breed_imgsz": config.breed_imgsz, "breed_batch": config.breed_batch,
                "breed_stride_frames": config.breed_stride_frames,
                "half": config.half,
                "crop_upscaler": "realesr-general-x4v3" if config.upscaler_weights else "opencv_lanczos4",
                "upscaler_weights_available": bool(config.upscaler_weights and config.upscaler_weights.is_file()),
                "upscaler_tile": config.upscaler_tile, "crop_max_scale": config.crop_upscale,
                "breed_weights_available": bool(config.breed_weights and config.breed_weights.is_file()),
                "max_upload_bytes": config.max_upload_bytes,
                "max_duration_seconds": config.max_duration_seconds,
                "retention_seconds": config.retention_seconds,
                "weights_available": config.weights.is_file()}

    @app.post("/jobs", status_code=202, dependencies=[Depends(authenticate)])
    async def upload(request: Request):
        if request.headers.get("content-type", "").split(";")[0] not in (
                "application/octet-stream", "video/mp4", "video/quicktime", "video/webm"):
            raise HTTPException(415, "Send the video as a raw binary request body")
        length = request.headers.get("content-length")
        if length is not None:
            try:
                declared_size = int(length)
            except ValueError:
                raise HTTPException(400, "Invalid Content-Length")
            if declared_size < 0 or declared_size > config.max_upload_bytes:
                raise HTTPException(413, "Video exceeds the 250 MiB upload limit")
        manager = request.app.state.manager
        try:
            job = manager.reserve()
        except CapacityError as exc:
            raise HTTPException(429, str(exc), headers={"Retry-After": "15"})
        total = 0
        if config.audio_visual_enabled:
            import hashlib
            digest = hashlib.sha256()
        try:
            # File names come from the server, never from an untrusted upload.
            async with asyncio.timeout(600):
                with (job.directory / "input.video").open("wb") as file:
                    async for chunk in request.stream():
                        if job.cancel.is_set():
                            raise HTTPException(408, "Upload expired")
                        total += len(chunk)
                        if total > config.max_upload_bytes:
                            raise HTTPException(413, "Video exceeds the upload limit")
                        await asyncio.to_thread(file.write, chunk)
                        if config.audio_visual_enabled:
                            digest.update(chunk)
            if not total:
                raise HTTPException(400, "Empty video")
            if config.audio_visual_enabled:
                job.source_sha256 = digest.hexdigest()
            manager.submit(job)
            return job.payload()
        except BaseException as exc:
            with manager.lock:
                job.status = "failed"
                job.cancel.set()
                manager.remove_if_safe(job)
            if isinstance(exc, TimeoutError):
                raise HTTPException(408, "Upload timed out. Try a shorter video or a faster connection.") from exc
            raise

    def get_job(manager, job_id):
        job = manager.jobs.get(job_id)
        if not job or job.cancel.is_set() or (job.expires_at and job.expires_at <= time.time()):
            raise HTTPException(404, "Video expired or was removed. Analyze the video again.")
        return job

    @app.get("/jobs/{job_id}", dependencies=[Depends(authenticate)])
    def status(request: Request, job_id: str):
        manager = request.app.state.manager
        with manager.lock:
            return get_job(manager, job_id).payload()

    @app.get("/jobs/{job_id}/video", dependencies=[Depends(authenticate)])
    def video(request: Request, job_id: str):
        manager = request.app.state.manager
        with manager.lock:
            job = get_job(manager, job_id)
            if job.status != "ready":
                raise HTTPException(409, "Video is not ready")
            job.readers += 1

        def release():
            with manager.lock:
                job.readers -= 1
                manager.remove_if_safe(job)

        return LeasedVideoResponse(job.directory / "result.mp4", media_type="video/mp4",
                            filename="bark_detected.mp4", content_disposition_type="inline",
                            release=release)

    if config.audio_visual_enabled:
        @app.get("/jobs/{job_id}/bark-playback", dependencies=[Depends(authenticate)])
        def bark_playback(request: Request, job_id: str):
            from .audio_visual.playback import approved_analysis_playback
            manager = request.app.state.manager
            with manager.lock:
                job = get_job(manager, job_id)
                if job.status != "ready" or not job.audio_visual or job.audio_visual["status"] != "ready":
                    raise HTTPException(409, "Bark playback is not ready")
                job.readers += 1

            def release():
                with manager.lock:
                    job.readers -= 1
                    manager.remove_if_safe(job)

            try:
                path = approved_analysis_playback(job.directory, expected_source_sha256=job.source_sha256)
            except (OSError, ValueError, TypeError, KeyError):
                release()
                raise HTTPException(404, "Bark playback unavailable") from None
            return LeasedVideoResponse(path, media_type="video/mp4",
                filename="bark-playback.mp4", content_disposition_type="inline", release=release)

        @app.get("/jobs/{job_id}/audio-visual/{format}", dependencies=[Depends(authenticate)])
        def audio_visual_export(request: Request, job_id: str, format: str):
            from .audio_visual.application import approved_export, EXPORT_NAMES
            if format not in EXPORT_NAMES:
                raise HTTPException(404, "Audio export format unavailable")
            manager = request.app.state.manager
            with manager.lock:
                job = get_job(manager, job_id)
                if job.status != "ready" or not job.audio_visual or job.audio_visual["status"] != "ready":
                    raise HTTPException(409, "Audio-visual export is not ready")
                try:
                    path = approved_export(job.directory, format, expected_source_sha256=job.source_sha256)
                except (OSError, ValueError, TypeError, KeyError):
                    raise HTTPException(404, "Audio-visual export unavailable") from None
                job.readers += 1
            def release():
                with manager.lock:
                    job.readers -= 1
                    manager.remove_if_safe(job)
            return LeasedVideoResponse(path,
                media_type="application/x-ndjson" if format == "jsonl" else "text/csv",
                filename=f"bark_audio_visual.{format}", release=release)

    @app.delete("/jobs/{job_id}", dependencies=[Depends(authenticate)], status_code=204)
    def delete(request: Request, job_id: str):
        # Idempotent deletion supports retries after interrupted connections.
        request.app.state.manager.delete(job_id)
        return Response(status_code=204)

    return app
