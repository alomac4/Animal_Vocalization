"""Local settings; secrets never belong in mobile source or a public repository."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DETECTION_SCOPES = ("full_clip", "bark_intervals")
VIDEO_ENCODERS = ("libx264", "h264_nvenc")


@dataclass(frozen=True)
class Settings:
    token: str
    runtime: Path
    weights: Path
    inference_python: Path
    max_upload_bytes: int = 250 * 1024 * 1024
    max_jobs: int = 2
    retention_seconds: int = 1800
    process_timeout_seconds: int = 1200
    max_duration_seconds: int = 300
    model_label: str = "Pretrained baseline — fine-tuned model not connected yet"
    device: str = "cuda:0"
    imgsz: int = 1536
    breed_weights: Path | None = None
    breed_conf: float = 0.25
    breed_imgsz: int = 960
    breed_batch: int = 4
    breed_stride_frames: int = 1
    dog_batch: int = 1
    upscaler_batch: int = 8
    track_link_seconds: float = 6.0
    track_reconnect_seconds: float = 15.0
    track_presence_seconds: float = 3.0
    track_presence_ratio: float = .05
    track_clip_presence_ratio: float = .03
    tracker_backend: str = "ocsort"
    distance_enabled: bool = False
    distance_focal_mm: float = 26.0
    distance_dog_extent_m: float = .65
    distance_backend: str = "depth_pro"
    depth_python: Path = ROOT / "backend/.depth-venv/Scripts/python.exe"
    depth_weights: Path = ROOT / "backend/assets/depth_pro.pt"
    crop_upscale: float = 4.0
    half: bool = True
    dog_conf: float = .25
    track_high_conf: float = .5
    track_new_conf: float = .6
    track_min_hits: int = 3
    track_buffer_seconds: float = 3.0
    upscaler_weights: Path | None = None
    upscaler_tile: int = 192
    bark_attribution_enabled: bool = False
    audio_visual_enabled: bool = False
    audio_visual_config: Path | None = None
    audio_visual_python: Path | None = None
    # "bark_intervals" runs dog detection only around audio bark proposals and
    # draws boxes only inside them. Opt-in; it requires the audio stage.
    detection_scope: str = "full_clip"
    bark_detection_padding_seconds: float = 1.0
    bark_track_presence_seconds: float = .5
    # Opt-in speed settings (docs/SPEED_OPTIMIZATIONS.md). Defaults keep the
    # reviewed cold, x264, every-frame behavior.
    preload_visual_models: bool = False
    video_encoder: str = "libx264"
    detect_stride_frames: int = 1
    warm_workers: bool = False
    render_threads: int = 2

    def __post_init__(self):
        if type(self.render_threads) is not int or not 1 <= self.render_threads <= 16:
            raise ValueError("render_threads must be an integer from 1 to 16")
        if type(self.preload_visual_models) is not bool or type(self.warm_workers) is not bool:
            raise ValueError("preload_visual_models and warm_workers must be boolean")
        if self.video_encoder not in VIDEO_ENCODERS:
            raise ValueError("video_encoder must be 'libx264' or 'h264_nvenc'")
        if type(self.detect_stride_frames) is not int or not 1 <= self.detect_stride_frames <= 4:
            raise ValueError("detect_stride_frames must be an integer from 1 to 4")
        if self.warm_workers and self.distance_enabled and self.distance_backend == "depth_pro":
            raise ValueError("Warm workers cannot be combined with Depth Pro distance")
        if self.detection_scope not in DETECTION_SCOPES:
            raise ValueError("detection_scope must be 'full_clip' or 'bark_intervals'")
        if self.detection_scope == "bark_intervals" and self.audio_visual_enabled is not True:
            raise ValueError("Bark-interval detection requires opt-in audio-visual analysis")
        padding = self.bark_detection_padding_seconds
        # The matcher reads +/-0.5 s of visual context around each bark.
        if type(padding) not in (int, float) or not math.isfinite(padding) or not .5 <= padding <= 5:
            raise ValueError("Bark detection padding must be 0.5-5 seconds")
        presence = self.bark_track_presence_seconds
        if type(presence) not in (int, float) or not math.isfinite(presence) or not 0 <= presence <= 3:
            raise ValueError("Bark track presence must be 0-3 seconds")
        if type(self.bark_attribution_enabled) is not bool or (self.bark_attribution_enabled and not self.audio_visual_enabled):
            raise ValueError("Bark attribution requires opt-in audio-visual analysis")
        if type(self.audio_visual_enabled) is not bool:
            raise ValueError("audio_visual_enabled must be boolean")
        if self.audio_visual_config is not None and not isinstance(self.audio_visual_config, Path):
            raise ValueError("audio_visual_config must be a local Path or None")
        if self.audio_visual_python is not None and not isinstance(self.audio_visual_python, Path):
            raise ValueError("audio_visual_python must be a local Path or None")
        if self.audio_visual_enabled and self.audio_visual_config is None:
            raise ValueError("Enabled audio-visual analysis requires an explicit local config")

    @classmethod
    def load(cls) -> Settings:
        config_path = Path(os.environ.get("BARK_CONFIG", ROOT / "backend" / "server.local.json"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        audio_visual_enabled = config.get("audio_visual_enabled", False)
        if type(audio_visual_enabled) is not bool:
            raise ValueError("audio_visual_enabled must be boolean")
        audio_visual_config = config.get("audio_visual_config")
        if audio_visual_config is not None and (not isinstance(audio_visual_config, str) or not audio_visual_config.strip()):
            raise ValueError("audio_visual_config must be an explicit local path")
        audio_visual_python = config.get("audio_visual_python")
        if audio_visual_python is not None and (not isinstance(audio_visual_python, str) or not audio_visual_python.strip()):
            raise ValueError("audio_visual_python must be an explicit local path")
        token = os.environ.get("BARK_API_TOKEN", config["token"])
        if len(token) < 32:
            raise ValueError("Use an API token with at least 32 characters")
        device = str(config.get("device", "cuda:0"))
        if not device.startswith("cuda:") or not device[5:].isdigit():
            raise ValueError("Inference requires an explicit CUDA device, such as cuda:0")
        imgsz = int(config.get("imgsz", 1536))
        if imgsz < 32 or imgsz > 2048 or imgsz % 32:
            raise ValueError("Inference image size must be a multiple of 32 between 32 and 2048")
        if not config.get("breed_weights"):
            raise ValueError("Configure the crop-only breed checkpoint with backend/configure.py")
        breed_conf = float(config.get("breed_conf", 0.25))
        if not 0 < breed_conf <= 1:
            raise ValueError("Breed confidence threshold must be greater than zero and at most one")
        breed_imgsz = int(config.get("breed_imgsz", 960))
        breed_batch = int(config.get("breed_batch", 4))
        breed_stride_frames = int(config.get("breed_stride_frames",1))
        dog_batch = int(config.get("dog_batch", 1))
        upscaler_batch = int(config.get("upscaler_batch", 8))
        track_link_seconds = float(config.get("track_link_seconds", 6))
        track_reconnect_seconds = float(config.get("track_reconnect_seconds", 15))
        track_presence_seconds = float(config.get("track_presence_seconds", 3))
        track_presence_ratio = float(config.get("track_presence_ratio", .05))
        track_clip_presence_ratio = float(config.get("track_clip_presence_ratio", .03))
        tracker_backend = str(config.get("tracker_backend", "ocsort"))
        from .distance import DistancePreset
        distance_enabled = config.get("distance_enabled", False)
        distance_backend = str(config.get("distance_backend", "depth_pro"))
        process_timeout = int(config.get("process_timeout_seconds", 3600 if distance_enabled and distance_backend == "depth_pro" else 1200))
        if not 60 <= process_timeout <= 7200:
            raise ValueError("Process timeout must be 60–7200 seconds")
        if distance_backend not in ("depth_pro", "pinhole"):
            raise ValueError("Unknown distance backend")
        if not isinstance(distance_enabled, bool):
            raise ValueError("distance_enabled must be boolean")
        distance = DistancePreset(float(config.get("distance_focal_mm", 26)),
                                  float(config.get("distance_dog_extent_m", .65)))
        if tracker_backend not in ("motion_color", "ocsort", "botsort", "fasttrack"):
            raise ValueError("Unsupported tracker backend")
        if not (0 <= track_reconnect_seconds <= 30 and 0 <= track_presence_seconds <= 10
                and 0 <= track_presence_ratio <= .1 and 0 <= track_clip_presence_ratio <= .1):
            raise ValueError("Invalid identity recovery/presence settings")
        if not 1 <= dog_batch <= 16 or not 1 <= upscaler_batch <= 8:
            raise ValueError("Dog batch must be 1–16 and upscaler batch 1–8")
        if not 0 <= track_link_seconds <= 10:
            raise ValueError("Track linking window must be 0–10 seconds")
        crop_upscale = float(config.get("crop_upscale", 4.0))
        half = config.get("half", True)
        if breed_imgsz < 32 or breed_imgsz > 2048 or breed_imgsz % 32:
            raise ValueError("Breed input size must be a multiple of 32 between 32 and 2048")
        if not 1 <= breed_batch <= 8 or not 1 <= crop_upscale <= 4:
            raise ValueError("Breed batch must be 1–8 and crop upscale limit must be 1–4")
        if not 1<=breed_stride_frames<=60:
            raise ValueError("Breed stride must be 1–60 frames")
        if not isinstance(half, bool):
            raise ValueError("half must be a boolean")
        dog_conf = float(config.get("dog_conf", .25))
        track_high_conf = float(config.get("track_high_conf", .5))
        track_new_conf = float(config.get("track_new_conf", .6))
        track_min_hits = int(config.get("track_min_hits", 3))
        track_buffer_seconds = float(config.get("track_buffer_seconds", 3))
        upscaler_tile = int(config.get("upscaler_tile", 192))
        if not 64 <= upscaler_tile <= 256:
            raise ValueError("Upscaler tile must be 64–256 pixels")
        if not 0 < dog_conf <= track_high_conf <= track_new_conf <= 1:
            raise ValueError("Require 0 < dog_conf <= track_high_conf <= track_new_conf <= 1")
        if track_min_hits != 3 or not 1 <= track_buffer_seconds <= 10:
            raise ValueError("Use three confirmation hits and a 1–10 second track buffer")
        detection_scope = config.get("detection_scope", "full_clip")
        if not isinstance(detection_scope, str):
            raise ValueError("detection_scope must be a string")
        return cls(preload_visual_models=config.get("preload_visual_models", False),
                   video_encoder=config.get("video_encoder", "libx264"),
                   detect_stride_frames=config.get("detect_stride_frames", 1),
                   warm_workers=config.get("warm_workers", False),
                   render_threads=config.get("render_threads", 2),
                   bark_attribution_enabled=config.get("bark_attribution_enabled", False),
                   detection_scope=detection_scope,
                   # No coercion: __post_init__ rejects booleans/strings explicitly.
                   bark_detection_padding_seconds=config.get("bark_detection_padding_seconds", 1.0),
                   bark_track_presence_seconds=config.get("bark_track_presence_seconds", .5),
                   audio_visual_enabled=audio_visual_enabled,
                   audio_visual_config=Path(audio_visual_config) if audio_visual_config is not None else None,
                   audio_visual_python=Path(audio_visual_python) if audio_visual_python is not None else None,
                   token=token, runtime=ROOT / "backend" / "runtime" / "jobs",
                   weights=Path(config["weights"]),
                   inference_python=Path(config["inference_python"]),
                    model_label=config.get("model_label", cls.model_label), device=device, imgsz=imgsz,
                    process_timeout_seconds=process_timeout,
                   breed_weights=Path(config["breed_weights"]), breed_conf=breed_conf,
                   breed_imgsz=breed_imgsz, breed_batch=breed_batch,breed_stride_frames=breed_stride_frames,
                   crop_upscale=crop_upscale, half=half,
                   dog_conf=dog_conf, track_high_conf=track_high_conf, track_new_conf=track_new_conf,
                    track_min_hits=track_min_hits, track_buffer_seconds=track_buffer_seconds,
                    upscaler_weights=Path(config["upscaler_weights"]) if config.get("upscaler_weights") else None,
                     upscaler_tile=upscaler_tile, dog_batch=dog_batch,
                      upscaler_batch=upscaler_batch, track_link_seconds=track_link_seconds,
                      track_reconnect_seconds=track_reconnect_seconds,
                      track_presence_seconds=track_presence_seconds, track_presence_ratio=track_presence_ratio,
                      track_clip_presence_ratio=track_clip_presence_ratio, tracker_backend=tracker_backend,
                      distance_enabled=distance_enabled, distance_focal_mm=distance.focal_equivalent_mm,
                       distance_dog_extent_m=distance.dog_extent_m, distance_backend=distance_backend,
                       depth_python=Path(config.get("depth_python", cls.depth_python)),
                       depth_weights=Path(config.get("depth_weights", cls.depth_weights)))
