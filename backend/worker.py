"""CUDA dog/crop-breed inference, track majority voting, and two-pass H.264 rendering."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

# Process-relative clock for startup diagnostics (imports, CUDA init, model load).
WORKER_STARTED = time.perf_counter()

if __package__:
    from .tracking import DogTracker, apply_track_breeds
    from .frame_batches import decoded_batches, bounded_batch_size
    from .distance import DistancePreset, format_distance
    from .detection_gate import load_gate
else:
    from tracking import DogTracker, apply_track_breeds
    from frame_batches import decoded_batches, bounded_batch_size
    from distance import DistancePreset, format_distance
    from detection_gate import load_gate


def emit(**event):
    print(json.dumps(event), flush=True)


def clip_dog_box(box, width, height):
    """Return valid half-open pixel bounds, or None for a degenerate detection."""
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        return None
    x1, y1 = max(0, min(width, math.floor(box[0]))), max(0, min(height, math.floor(box[1])))
    x2, y2 = max(0, min(width, math.ceil(box[2]))), max(0, min(height, math.ceil(box[3])))
    return (x1, y1, x2, y2) if x2 - x1 >= 2 and y2 - y1 >= 2 else None


def select_breed(result, width, height, threshold):
    """One conservative label per crop; never substitute breed boxes for dog boxes."""
    if result.boxes is None:
        return None
    candidates = []
    for box, score, class_id in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                    result.boxes.cls.tolist()):
        bounds = clip_dog_box(box, width, height)
        if bounds is None or not math.isfinite(score) or score < threshold or not math.isfinite(class_id):
            continue
        x1, y1, x2, y2 = bounds
        # Reject tiny background dogs and detections not containing the crop center.
        if not (x1 <= width / 2 <= x2 and y1 <= height / 2 <= y2):
            continue
        if (x2 - x1) * (y2 - y1) < 0.20 * width * height:
            continue
        name = result.names.get(int(class_id))
        if name and str(name).lower() != "dog":
            candidates.append((float(score), str(name).replace("_", " ")))
    if not candidates:
        return None
    score, name = max(candidates, key=lambda item: item[0])
    return {"name": name, "confidence": score}


def crop_upscale_size(width, height, target, max_scale):
    """Only enlarge, preserving aspect ratio; avoid huge intermediate crop allocations."""
    scale = min(max_scale, max(1.0, target / max(width, height)))
    return max(2, round(width * scale)), max(2, round(height * scale))


def upscale_dog_crop(crop, target, max_scale):
    """Lanczos interpolation, not neural super-resolution or a segmentation mask."""
    import cv2
    height, width = crop.shape[:2]
    size = crop_upscale_size(width, height, target, max_scale)
    if size == (width, height):
        return crop
    return cv2.resize(crop, size, interpolation=cv2.INTER_LANCZOS4)


def crop_appearance(crop):
    """Small central HSV descriptor, not learned animal re-identification."""
    import cv2
    height, width = crop.shape[:2]
    inset_x, inset_y = width // 6, height // 6
    center = crop[inset_y:height - inset_y, inset_x:width - inset_x]
    hsv = cv2.cvtColor(cv2.resize(center, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    colors = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
    brightness = cv2.calcHist([hsv], [2], None, [16], [0, 256]).ravel()
    return tuple(float(value) for value in (.8 * colors / max(1, float(colors.sum()))).tolist()) + tuple(
        float(value) for value in (.2 * brightness / max(1, float(brightness.sum()))).tolist())


def infer_dog_regions(frame, dog_model, breed_model, args, dog_classes, timings=None, upscaler=None):
    """Single-frame compatibility entry point; video processing uses bounded batches."""
    return infer_frame_batch([frame], dog_model, breed_model, args, dog_classes, timings, upscaler)[0]


def infer_frame_batch(frames, dog_model, breed_model, args, dog_classes, timings=None, upscaler=None,
                      breed_mask=None):
    """Batch original frames, then batch crops across frames without losing ownership."""
    if not frames:
        return []
    start = time.perf_counter()
    dog_conf = getattr(args, "dog_conf", .25)
    results = dog_model.predict(frames[0] if len(frames) == 1 else frames,
                               device=args.device, imgsz=args.imgsz, rect=False, conf=dog_conf,
                               iou=0.5, agnostic_nms=True, classes=dog_classes,
                               batch=len(frames), quantize=16 if args.half else 32, verbose=False, save=False)
    if len(results) != len(frames):
        raise RuntimeError("Dog model returned a different number of results than frames")
    detections = [[] for _ in frames]
    if timings is not None:
        timings["dog_seconds"] += time.perf_counter() - start
    breed_candidates = []
    if breed_mask is not None and (not isinstance(breed_mask,list) or len(breed_mask)!=len(frames)
                                   or any(type(value) is not bool for value in breed_mask)):
        raise ValueError("Breed mask must align with the frame batch")
    for frame_index, (frame, result) in enumerate(zip(frames, results)):
        if result.boxes is None:
            continue
        height, width = frame.shape[:2]
        for box, confidence in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            bounds = clip_dog_box(box, width, height)
            if bounds is not None and math.isfinite(confidence) and dog_conf <= confidence <= 1:
                x1,y1,x2,y2=bounds;crop=frame[y1:y2,x1:x2].copy()
                detection={"box":bounds,"confidence":float(confidence),"breed":None,
                           "appearance":crop_appearance(crop),"breed_evaluated":False}
                detections[frame_index].append(detection)
                if breed_mask is None or breed_mask[frame_index]:
                    breed_candidates.append((detection,crop))
    if not breed_candidates:
        return detections
    # Keep at most breed_batch enhanced crops alive, even in dense scenes.
    for offset in range(0, len(breed_candidates), args.breed_batch):
        start = time.perf_counter()
        chunk = breed_candidates[offset:offset + args.breed_batch]
        crops = [crop for _,crop in chunk]
        if upscaler and callable(getattr(upscaler, "enhance_many", None)):
            crops = upscaler.enhance_many(crops, args.breed_imgsz, args.crop_upscale)
        else:
            crops = [upscaler.enhance(crop, args.breed_imgsz, args.crop_upscale) if upscaler
                     else upscale_dog_crop(crop, args.breed_imgsz, args.crop_upscale) for crop in crops]
        if timings is not None:
            timings["upscale_seconds"] += time.perf_counter() - start
        start = time.perf_counter()
        results = breed_model.predict(crops, device=args.device, imgsz=args.breed_imgsz, rect=False,
                                      conf=args.breed_conf, iou=0.5, agnostic_nms=True,
                                      batch=len(crops), quantize=16 if args.half else 32, verbose=False, save=False)
        if len(results) != len(crops):
            raise RuntimeError("Breed model returned a different number of results than dog crops")
        for (detection,_),crop,breed_result in zip(chunk,crops,results):
            crop_height, crop_width = crop.shape[:2]
            detection["breed"]=select_breed(breed_result,crop_width,crop_height,args.breed_conf)
            detection["breed_evaluated"]=True
        if timings is not None:
            timings["breed_seconds"] += time.perf_counter() - start
    return detections


MODEL_ARGUMENTS = ("weights", "breed_weights", "device", "imgsz", "breed_imgsz", "half",
                   "upscaler_weights", "upscaler_tile", "upscaler_batch")


def load_models(args, timings=None):
    """Load and validate both detectors (and the optional neural upscaler)."""
    from ultralytics import YOLO
    load_start = time.perf_counter()
    model = YOLO(str(args.weights))
    breed_model = YOLO(str(args.breed_weights))
    upscaler = None
    if getattr(args, "upscaler_weights", None):
        if __package__:
            from .super_resolution import NeuralCropUpscaler
        else:
            from super_resolution import NeuralCropUpscaler
        upscaler = NeuralCropUpscaler(args.upscaler_weights, args.device, args.half,
                                     getattr(args, "upscaler_tile", 192),
                                     getattr(args, "upscaler_batch", 8))
    if model.task != "detect" or breed_model.task != "detect":
        raise ValueError("Both checkpoints must be object detection models.")
    if len(breed_model.names) < 2 or all(name.lower() == "dog" for name in breed_model.names.values()):
        raise ValueError("Configured breed checkpoint has no breed classes.")
    dog_classes = [int(key) for key, name in model.names.items() if name.lower() == "dog"]
    if not dog_classes:
        raise ValueError("Configured weights must be a dog detector, not a breed detector.")
    if timings is not None:
        timings["model_load_seconds"] = time.perf_counter() - load_start
    return {"dog": model, "breed": breed_model, "upscaler": upscaler, "dog_classes": dog_classes,
            "signature": {name: str(getattr(args, name, None)) for name in MODEL_ARGUMENTS}}


def warm_up_models(models, args, timings=None):
    """One blank forward per model at the real input sizes and batch shapes.

    Only used when models are loaded ahead of the job (gate preloading, warm
    workers), so CUDA/cuDNN initialization overlaps other work. A blank frame
    has no detections, so no tracker or breed state is touched.
    """
    import numpy as np
    start = time.perf_counter()
    common = dict(device=args.device, rect=False, iou=0.5, agnostic_nms=True,
                  quantize=16 if args.half else 32, verbose=False, save=False)
    frames = [np.zeros((720, 1280, 3), dtype=np.uint8)] * max(1, getattr(args, "dog_batch", 1))
    models["dog"].predict(frames[0] if len(frames) == 1 else frames, imgsz=args.imgsz,
                          conf=getattr(args, "dog_conf", .25), classes=models["dog_classes"],
                          batch=len(frames), **common)
    crops = [np.zeros((args.breed_imgsz, args.breed_imgsz, 3), dtype=np.uint8)] * args.breed_batch
    models["breed"].predict(crops, imgsz=args.breed_imgsz, conf=args.breed_conf, batch=len(crops), **common)
    if timings is not None:
        timings["warmup_seconds"] = time.perf_counter() - start


_NVENC_AVAILABLE = {}


def nvenc_available(ffmpeg):
    """Probe once whether this FFmpeg build can open an NVENC session on this GPU."""
    if ffmpeg not in _NVENC_AVAILABLE:
        try:
            result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                                     "-i", "color=c=black:s=256x256:r=1:d=1", "-frames:v", "1",
                                     "-c:v", "h264_nvenc", "-f", "null", "-"],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=30)
            _NVENC_AVAILABLE[ffmpeg] = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _NVENC_AVAILABLE[ffmpeg] = False
    return _NVENC_AVAILABLE[ffmpeg]


def video_encoder_arguments(args):
    """(ffmpeg codec arguments, encoder name). NVENC is opt-in with an x264 fallback."""
    if getattr(args, "video_encoder", "libx264") == "h264_nvenc":
        if nvenc_available(args.ffmpeg):
            # Constant-quality VBR, comparable to x264 CRF 23 for review playback.
            return ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr",
                    "-cq", "23", "-b:v", "0", "-pix_fmt", "yuv420p"], "h264_nvenc"
        return (["-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p"], "libx264_nvenc_unavailable")
    return ["-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p"], "libx264"


def interpolate_skipped_boxes(observations, skipped, max_gap):
    """Fill frames skipped by --detect-stride-frames with interpolated track boxes.

    Only a track observed on both sides of a gap made entirely of stride-skipped
    frames is filled; real misses and gate-skipped frames stay empty. The tracker
    and presence/breed statistics only ever saw real detections.
    """
    records = [json.loads(line) for line in observations.read_text(encoding="utf-8").splitlines()]
    last, added = {}, {}
    for record in records:
        frame = record["frame"]
        for detection in record["detections"]:
            track = detection["track_id"]
            if track in last:
                previous_frame, previous = last[track]
                gap = frame - previous_frame
                if 1 < gap <= max_gap and all(previous_frame + step in skipped for step in range(1, gap)):
                    for step in range(1, gap):
                        weight = step / gap
                        box = [round(a + (b - a) * weight) for a, b in zip(previous["box"], detection["box"])]
                        added.setdefault(previous_frame + step, []).append(
                            {"box": box, "confidence": min(previous["confidence"], detection["confidence"]),
                             "track_id": track, "interpolated": True})
            last[track] = (frame, detection)
    count = 0
    with observations.open("w", encoding="utf-8") as handle:
        for record in records:
            extra = added.get(record["frame"], [])
            count += len(extra)
            handle.write(json.dumps({"frame": record["frame"],
                                     "detections": record["detections"] + extra}) + "\n")
    return count


def detection_label(detection):
    """Keep the exported video uncluttered; breed details belong in job metadata."""
    label = f"Dog #{detection['track_id']}" if detection.get("track_id") else "Dog"
    return f"{label} | {format_distance(detection['distance'])}" if "distance" in detection else label


def draw_bark_badge(cv2, frame, width, height):
    """Mark frames inside an audio bark proposal; not a barking-dog attribution."""
    label, color = "Possible bark | visible dogs are candidates", (29, 76, 185)
    scale = .6
    text_width, text_height = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
    if text_width > width - 16:
        scale *= max(1, width - 16) / text_width
        text_width, text_height = width - 16, max(1, round(text_height * scale / .6))
    right, bottom = min(width - 1, 8 + text_width + 8), min(height - 1, 6 + text_height + 10)
    cv2.rectangle(frame, (4, 4), (right, bottom), color, -1)
    cv2.putText(frame, label, (8, max(1, bottom - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 248, 236), 2, cv2.LINE_AA)


def dog_statistics(winners):
    """One row per final identity, using the exact same display IDs as rendering."""
    rows = {}
    for detection in apply_track_breeds([{"track_id": key} for key in winners], winners):
        dog_id, breed = detection["track_id"], detection["breed"]
        rows[dog_id] = {"dog_id": dog_id, "name": f"Dog #{dog_id}",
                        "breed": breed["name"] if breed else None,
                        "votes": breed["votes"] if breed else 0,
                        "known_votes": breed["known_votes"] if breed else 0,
                        "observed_frames": winners[detection["source_track_id"]].get("observed_frames", 0)}
    return [rows[key] for key in sorted(rows)]


def process(args, models=None):
    """One video. ``models`` are preloaded detectors from a warm worker, if any."""
    import cv2
    import torch

    total_start = time.perf_counter()
    reused_models = models is not None
    depth_client = None
    distance_backend = getattr(args, "distance_backend", "pinhole")
    distance_preset = (DistancePreset(getattr(args, "distance_focal_mm", 26), getattr(args, "distance_dog_extent_m", .65))
                       if getattr(args, "distance_enabled", False) and distance_backend == "pinhole" else None)
    timings = {"dog_seconds": 0.0, "upscale_seconds": 0.0, "breed_seconds": 0.0,
               "decode_seconds": 0.0, "draw_encode_seconds": 0.0, "tracking_seconds": 0.0,
                "render_decode_seconds": 0.0, "depth_seconds": 0.0, "depth_load_seconds": 0.0}
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    if not args.device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU inference is required. Check NVIDIA drivers and the inference Python environment.")
    gpu_index = int(args.device.split(":", 1)[1])
    if gpu_index >= torch.cuda.device_count():
        raise RuntimeError(f"Configured CUDA device {args.device} is unavailable.")
    if reused_models and getattr(args, "distance_enabled", False) and getattr(args, "distance_backend", "pinhole") == "depth_pro":
        raise ValueError("Warm workers cannot release detectors for Depth Pro; use cold workers.")
    if models is None and getattr(args, "wait_for_gate", False):
        # Bark-interval preloading: load and warm both detectors while the server
        # is still computing the audio gate, then wait for its release line.
        models = load_models(args, timings)
        warm_up_models(models, args, timings)
        timings["startup_seconds"] = time.perf_counter() - WORKER_STARTED
        emit(status="waiting_for_gate")
        wait_start = time.perf_counter()
        if sys.stdin.readline().strip() != "go":
            raise RuntimeError("Detection gate was not released")
        timings["gate_wait_seconds"] = time.perf_counter() - wait_start
    # Optional audio-selected original frames. Without a gate, every frame is
    # analyzed and drawn (the full-clip behavior).
    gate = (load_gate(args.detect_ranges, source_sha256=getattr(args, "bark_source_sha256", None))
            if getattr(args, "detect_ranges", None) else None)
    detection_scope = "full_clip" if gate is None else "bark_intervals"
    emit(device=args.device, gpu=torch.cuda.get_device_name(gpu_index), imgsz=args.imgsz,
         detection_scope=detection_scope,
         breed_imgsz=args.breed_imgsz, half=args.half,
         crop_upscaler="realesr-general-x4v3" if getattr(args, "upscaler_weights", None) else "opencv_lanczos4",
          crop_max_scale=args.crop_upscale, breed_batch=args.breed_batch,
          dog_batch=getattr(args, "dog_batch", 4), upscaler_batch=getattr(args, "upscaler_batch", 8))
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        raise ValueError("Cannot decode this video. Try a standard MP4 or MOV file.")
    encoder = None
    silent = args.output.with_name("silent.mp4")
    observations = args.output.with_name("track-observations.jsonl")
    depth_observations = args.output.with_name("bark-depth-observations.jsonl")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps < 1 or fps > 120:
            raise ValueError("Unsupported frame rate. Use a video between 1 and 120 fps.")
        if expected_frames > args.max_duration * fps + 1:
            raise ValueError(f"Video is too long. Maximum duration is {args.max_duration // 60} minutes.")
        ok, frame = capture.read()
        if not ok:
            raise ValueError("This video has no decodable frames.")
        height, width = frame.shape[:2]
        if max(height, width) > 4096 or min(height, width) < 16:
            raise ValueError("Use a video up to 4096 pixels per side.")
        # Limit output size for encoding cost and mobile playback, not model device.
        scale = min(1, 1280 / max(height, width))
        target_width = max(2, int(width * scale) // 2 * 2)
        target_height = max(2, int(height * scale) // 2 * 2)
        if models is None:
            models = load_models(args, timings)
            timings["startup_seconds"] = time.perf_counter() - WORKER_STARTED
        elif reused_models:
            if any(models["signature"][name] != str(getattr(args, name, None)) for name in MODEL_ARGUMENTS):
                raise ValueError("Warm worker models differ from this job's model settings.")
            timings["model_load_seconds"] = 0.0
            timings["startup_seconds"] = 0.0
        model, breed_model, upscaler = models["dog"], models["breed"], models["upscaler"]
        dog_classes = models["dog_classes"]
        if not reused_models:
            models = None  # Cold worker: let the Depth Pro branch release these tensors.
        # First pass: infer every frame and record boxes/IDs, never decoded frames.
        # This spool is job-local and deleted on success, failure or cancellation.
        tracker_backend = getattr(args, "tracker_backend", "motion_color")
        if tracker_backend != "motion_color":
            if __package__:
                from .temporal_tracking import TemporalDogTracker
            else:
                from temporal_tracking import TemporalDogTracker
            tracker = TemporalDogTracker(fps, tracker_backend,
                                         min_hits=getattr(args, "track_min_hits", 3),
                                         high_conf=getattr(args, "track_high_conf", .5),
                                         new_conf=getattr(args, "track_new_conf", .6),
                                         low_conf=getattr(args, "dog_conf", .25),
                                         buffer_seconds=getattr(args, "track_reconnect_seconds", 15))
        else:
            tracker = DogTracker(max_gap=max(1, round(fps * getattr(args, "track_buffer_seconds", 3))),
                             minimum_iou=.15, new_conf=getattr(args, "track_new_conf", .6),
                             high_conf=getattr(args, "track_high_conf", .5),
                             low_conf=getattr(args, "dog_conf", .25),
                             min_hits=getattr(args, "track_min_hits", 3),
                              confirmation_window=max(3, round(fps)), tentative_gap=max(1, round(fps * .5)),
                              reconnect_gap=max(0, round(fps * getattr(args, "track_reconnect_seconds", 15))))
        frames = detections = breed_labeled = breed_crops = analyzed_frames = 0
        # Opt-in: detect on every Nth eligible frame; the tracker still advances on
        # every frame and skipped frames later receive interpolated boxes.
        detect_stride = getattr(args, "detect_stride_frames", 1)
        stride_skipped = set()
        tracker_frames = 0
        effective_batch = bounded_batch_size(frame, getattr(args, "dog_batch", 1))
        emit(status="detecting", progress=0 if expected_frames > 0 else None)
        with observations.open("w", encoding="utf-8") as spool:
            batches = decoded_batches(capture, frame, effective_batch, timings)
            try:
                for batch in batches:
                    if frames + len(batch) > math.ceil(args.max_duration * fps):
                        raise ValueError("Decoded video exceeds the maximum duration.")
                    # Gated frames are still decoded and passed to the tracker as
                    # empty observations; only model inference is skipped.
                    eligible = [offset for offset in range(len(batch))
                                if gate is None or frames + offset in gate.detect]
                    selected = [offset for offset in eligible if (frames + offset) % detect_stride == 0]
                    if detect_stride > 1:
                        stride_skipped.update(frames + offset for offset in eligible
                                              if (frames + offset) % detect_stride)
                    selected_frames=[batch[offset] for offset in selected]
                    breed_mask=[(frames+offset)%getattr(args,"breed_stride_frames",1)==0 for offset in selected]
                    inferred = (infer_frame_batch(selected_frames,model,breed_model,args,dog_classes,timings,
                                                  upscaler,breed_mask=breed_mask) if selected else [])
                    if len(inferred) != len(selected):
                        raise RuntimeError("Inference returned a different number of results than frames")
                    batch_regions = [[] for _ in batch]
                    for offset, regions in zip(selected, inferred):
                        batch_regions[offset] = regions
                    analyzed_frames += len(selected)
                    for frame_index, regions in enumerate(batch_regions):
                        if detect_stride > 1 and frames in stride_skipped:
                            # Never show the tracker a frame that was not examined:
                            # ByteTrack-family trackers drop unconfirmed tracks on an
                            # empty next frame. Boxes are interpolated afterwards.
                            spool.write(json.dumps({"frame": frames, "detections": []}) + "\n")
                            frames += 1
                            continue
                        tracking_start = time.perf_counter()
                        # Tracker-local sequence: consecutive examined (or gate-skipped) frames.
                        tracked_regions = (tracker.update(regions, tracker_frames) if tracker_backend == "motion_color"
                                           else tracker.update(regions, tracker_frames, batch[frame_index]))
                        tracker_frames += 1
                        timings["tracking_seconds"] += time.perf_counter() - tracking_start
                        detections += len(regions)
                        breed_crops += sum(region.get("breed_evaluated") is True for region in regions)
                        breed_labeled += sum(region["breed"] is not None for region in regions)
                        spool.write(json.dumps({"frame": frames, "detections": [
                            {"box": region["box"], "confidence": region["confidence"],
                             "track_id": region["track_id"]} for region in tracked_regions]}) + "\n")
                        frames += 1
                        if frames == 1 or frames % 5 == 0:
                            emit(status="detecting", frames=frames, detection_count=detections,
                                 breed_crop_count=breed_crops, breed_labeled_count=breed_labeled,
                                 progress=min(0.99, frames / expected_frames) if expected_frames > 0 else None)
            finally:
                batches.close()
        # Require enough actual detections, not merely a long first-to-last span.
        # Short videos are capped at their decoded length so smoke/short clips work.
        # Gated runs only observe bark frames, so presence is relative to them.
        observable = frames if gate is None and detect_stride == 1 else analyzed_frames
        presence_seconds = (getattr(args, "track_presence_seconds", 3) if gate is None
                            else getattr(args, "bark_track_presence_seconds", .5))
        # Presence counts real detections, so a stride divides the frames per second.
        minimum_presence = min(observable, max(math.ceil(fps * presence_seconds / detect_stride),
                                               math.ceil(observable * getattr(args, "track_clip_presence_ratio", .03))))
        interpolated_boxes = (interpolate_skipped_boxes(observations, stride_skipped, detect_stride)
                              if detect_stride > 1 else 0)
        winners = tracker.final_consensus(
            max_link_gap=max(0, round(fps * getattr(args, "track_reconnect_seconds", 15))),
            min_observations=minimum_presence,
            min_relative_presence=getattr(args, "track_presence_ratio", .05))
        gate_status = None if gate is None else gate.status
        if gate is not None and gate.frame_count is not None and frames != gate.frame_count:
            # OpenCV and FFprobe disagree on the frame sequence, so bark frame
            # indices cannot be trusted: abstain from every dog claim and box.
            gate_status = "frame_count_mismatch"
            winners = {}
        identities = {entry["identity_id"] for entry in winners.values()}
        tracked_count = len(identities)
        labeled_tracks = len({entry["identity_id"] for entry in winners.values() if entry["breed"] is not None})
        sr_metrics = {name: getattr(upscaler, name, 0) for name in
                      ("neural_crops", "skipped_crops", "tiles", "model_calls", "host_transfers", "host_pixels")}
        if getattr(args, "distance_enabled", False) and distance_backend == "depth_pro":
            # Rendering no longer needs detection/breed/SR weights. Release their
            # GPU tensors before loading the large depth model in its own process.
            import gc
            del model, breed_model, upscaler
            upscaler = None
            gc.collect()
            torch.cuda.empty_cache()
            if __package__:
                from .depth_distance import DepthProClient
            else:
                from depth_distance import DepthProClient
            start = time.perf_counter()
            depth_client = DepthProClient(args.depth_python, args.depth_weights, args.device)
            timings["depth_load_seconds"] = time.perf_counter() - start
        emit(status="rendering", progress=None, frames=frames, detection_count=detections,
             breed_crop_count=breed_crops, breed_labeled_count=breed_labeled,
             tracked_dog_count=tracked_count, breed_labeled_track_count=labeled_tracks,
             dog_statistics=dog_statistics(winners),
              distance_estimation=(depth_client.metadata() if depth_client else
                                   distance_preset.metadata() if distance_preset else None))
        # Restart decode instead of retaining frames in memory; final votes apply
        # to early/unknown observations as well as later known ones.
        capture.release()
        capture = cv2.VideoCapture(str(args.input))
        if not capture.isOpened():
            raise ValueError("Cannot reopen the input video for rendering.")
        # Opt-in: more OpenCV threads for the render pass (INTER_AREA downscale of
        # every frame dominates at 1080p); results are identical, only faster.
        cv2.setNumThreads(getattr(args, "render_threads", 2))
        codec_arguments, encoder_name = video_encoder_arguments(args)
        command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "bgr24", "-s", f"{target_width}x{target_height}", "-r", str(fps),
                   "-i", "pipe:0", "-an", *codec_arguments, str(silent)]
        depth_handle=(depth_observations.open("x",encoding="utf-8")
                      if depth_client and gate is not None and getattr(args,'bark_observations',None) else None)
        with args.output.with_name("encoding.log").open("wb") as error_log, observations.open(encoding="utf-8") as spool:
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=error_log)
            rendered_frames = 0
            consensus_labeled = 0
            distance_available = distance_unavailable = 0
            try:
                for line in spool:
                    record = json.loads(line)
                    if record["frame"] != rendered_frames:
                        raise RuntimeError("Tracking records are out of frame order.")
                    decode_start = time.perf_counter()
                    ok, frame = capture.read()
                    timings["render_decode_seconds"] += time.perf_counter() - decode_start
                    if not ok:
                        raise ValueError("Video decode ended before all tracked frames were rendered.")
                    if frame.shape[:2] != (height, width):
                        raise ValueError("Videos with changing frame dimensions are unsupported.")
                    # Padding frames feed tracking/matching but are never drawn.
                    displayed = gate is None or (gate_status != "frame_count_mismatch"
                                                 and rendered_frames in gate.display)
                    regions = apply_track_breeds(record["detections"], winners) if displayed else []
                    if depth_client and regions:
                        start = time.perf_counter()
                        distances = depth_client.estimate(frame, regions)
                        timings["depth_seconds"] += time.perf_counter() - start
                        for detection, distance in zip(regions, distances):
                            detection["distance"] = distance
                    if depth_handle is not None:
                        depth_handle.write(json.dumps(dict(frame=rendered_frames,depths=[
                            dict(source_track_id=detection['source_track_id'],metres=detection['distance']['metres'])
                            for detection in regions if detection.get('distance') is not None]))+'\n')
                    draw_start = time.perf_counter()
                    frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
                    if gate is not None and displayed:
                        # Under the boxes, so a dog's ID label stays readable.
                        draw_bark_badge(cv2, frame, target_width, target_height)
                    for detection in regions:
                        if distance_preset:
                            detection["distance"] = distance_preset.estimate(detection["box"], width, height)
                        if "distance" in detection:
                            distance_available += int(detection["distance"] is not None)
                            distance_unavailable += int(detection["distance"] is None)
                        bx1, by1, bx2, by2 = detection["box"]
                        x1, y1 = int(bx1 * target_width / width), int(by1 * target_height / height)
                        x2 = min(target_width - 1, math.ceil(bx2 * target_width / width))
                        y2 = min(target_height - 1, math.ceil(by2 * target_height / height))
                        color = (125,125,125) if gate is not None else (29,76,185)
                        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
                        label = detection_label(detection)
                        font_scale = 0.5
                        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0]
                        if text_width > target_width - 8:
                            font_scale *= (target_width - 8) / text_width
                            text_width = target_width - 8
                        text_x = max(0, min(x1, target_width - text_width - 4))
                        text_y = min(target_height - 4, max(17, y1 - 6))
                        cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                                    font_scale, (255, 248, 236), 3, cv2.LINE_AA)
                        cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                                    font_scale, color, 1, cv2.LINE_AA)
                        consensus_labeled += int(detection["breed"] is not None)
                    if (distance_preset or depth_client) and displayed:
                        notice = (depth_client or distance_preset).notice()
                        notice_scale = min(.45, max(.15, (target_width - 8) / max(1, cv2.getTextSize(
                            notice, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0])))
                        cv2.putText(frame, notice, (4, target_height-6), cv2.FONT_HERSHEY_SIMPLEX,
                                    notice_scale, (0,0,0), 3, cv2.LINE_AA)
                        cv2.putText(frame, notice, (4, target_height-6), cv2.FONT_HERSHEY_SIMPLEX,
                                    notice_scale, (255,248,236), 1, cv2.LINE_AA)
                    encoder.stdin.write(frame.tobytes())
                    timings["draw_encode_seconds"] += time.perf_counter() - draw_start
                    rendered_frames += 1
                    if rendered_frames == 1 or rendered_frames % 5 == 0:
                        emit(status="rendering", progress=min(0.99, rendered_frames / frames),
                             rendered_frames=rendered_frames)
            finally:
                encoder.stdin.close()
                try:
                    encoder.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    encoder.kill()
                    encoder.wait()
            if encoder.returncode:
                raise RuntimeError("Video encoding failed.")
            if rendered_frames != frames:
                raise RuntimeError("The final video is missing tracked frames.")
        if depth_handle is not None:
            depth_handle.close();depth_handle=None
        emit(status="rendering", progress=None, frames=frames, detection_count=detections,
             breed_crop_count=breed_crops, breed_labeled_count=breed_labeled,
             consensus_labeled_count=consensus_labeled, rendered_frames=rendered_frames)
        if getattr(args, 'bark_observations', None):
            # Optional private evidence follows final display-ID mapping. Failure
            # affects matching only, never the existing rendered video.
            try:
                if __package__:
                    from .audio_visual.bark_visual import write_observations
                else:
                    from audio_visual.bark_visual import write_observations
                write_observations(observations, args.bark_observations, winners,
                    source_sha256=args.bark_source_sha256, frame_count=frames,width=width,height=height,
                    depth_spool=depth_observations if depth_observations.exists() else None)
            except Exception:
                args.bark_observations.unlink(missing_ok=True)
        # Take optional audio from original input; never overlay boxes in the client.
        subprocess.run([args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(silent), "-i", str(args.input), "-map", "0:v:0", "-map", "1:a:0?",
                        "-c:v", "copy", "-c:a", "aac", "-threads", "2", "-t", str(frames / fps),
                        "-movflags", "+faststart", str(args.output)], check=True, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=sys.stderr)
        emit(performance={**{key: round(value, 4) for key, value in timings.items()},
                          "total_seconds": round(time.perf_counter() - total_start, 4),
                          "video_seconds": round(frames / fps, 4), "frames": frames,
                          "detection_scope": detection_scope, "analyzed_frames": analyzed_frames,
                          "detect_stride_frames": detect_stride, "interpolated_boxes": interpolated_boxes,
                          "video_encoder": encoder_name, "warm_models_reused": reused_models,
                          "skipped_detection_frames": frames - analyzed_frames,
                          "bark_gate_status": gate_status,
                          "bark_interval_count": gate.interval_count if gate else None,
                          "bark_detection_interval_count": gate.detection_interval_count if gate else None,
                          "bark_display_frames": gate.display.frame_total if gate else None,
                          "tracked_dog_count": tracked_count, "breed_labeled_track_count": labeled_tracks,
                           "confirmed_tracklet_count": len(winners),
                           "linked_tracklet_count": len(winners) - tracked_count,
                           "dog_batch": effective_batch, "breed_batch": args.breed_batch,
                            "breed_stride_frames":getattr(args,"breed_stride_frames",1),
                           "upscaler_batch": getattr(args, "upscaler_batch", 8),
                           "candidate_track_count": tracker.next_id - 1,
                            "tracker_backend": tracker_backend,
                             "distance_estimated_boxes": distance_available,
                             "distance_unavailable_boxes": distance_unavailable,
                             "depth_frames": depth_client.frames if depth_client else 0,
                              "depth_peak_allocated_mib": depth_client.peak_allocated_mib if depth_client else 0,
                            "recovered_track_count": tracker.recovered_tracks,
                            "presence_rejected_identities": tracker.presence_rejected_identities,
                            "presence_rejected_tracklets": tracker.presence_rejected_tracklets,
                            "presence_minimum_frames": minimum_presence,
                            "discarded_candidate_track_count": tracker.next_id - 1 - len(winners),
                           "consensus_labeled_count": consensus_labeled,
                           "neural_upscaled_crops": sr_metrics["neural_crops"],
                           "upscaler_bypassed_crops": sr_metrics["skipped_crops"],
                           "upscaler_tiles": sr_metrics["tiles"],
                            "upscaler_model_calls": sr_metrics["model_calls"],
                            "upscaler_host_transfers": sr_metrics["host_transfers"],
                            "upscaler_host_bytes": sr_metrics["host_pixels"] * 3})
    finally:
        if 'depth_handle' in locals() and depth_handle is not None:depth_handle.close()
        if depth_client:
            depth_client.close()
        capture.release()
        if encoder and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        silent.unlink(missing_ok=True)
        observations.unlink(missing_ok=True)
        depth_observations.unlink(missing_ok=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serve", action="store_true",
                        help="Opt-in warm worker: load models once, then read job requests on stdin.")
    parser.add_argument("--wait-for-gate", action="store_true",
                        help="Load and warm models, then wait for 'go' on stdin before reading the gate.")
    parser.add_argument("--video-encoder", choices=("libx264", "h264_nvenc"), default="libx264")
    parser.add_argument("--detect-stride-frames", type=int, default=1)
    parser.add_argument("--render-threads", type=int, default=2)
    parser.add_argument("--bark-observations", type=Path)
    parser.add_argument("--bark-source-sha256")
    parser.add_argument("--detect-ranges", type=Path,
                        help="Private bark gate JSON: detect and draw only audio-selected frames.")
    parser.add_argument("--bark-track-presence-seconds", type=float, default=.5)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--breed-weights", type=Path, required=True)
    parser.add_argument("--breed-conf", type=float, default=0.25)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--max-duration", type=int, default=300)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=1536)
    parser.add_argument("--breed-imgsz", type=int, default=960)
    parser.add_argument("--breed-batch", type=int, default=4)
    parser.add_argument("--breed-stride-frames",type=int,default=1)
    parser.add_argument("--dog-batch", type=int, default=1)
    parser.add_argument("--crop-upscale", type=float, default=4.0)
    parser.add_argument("--upscaler-weights", type=Path)
    parser.add_argument("--upscaler-tile", type=int, default=192)
    parser.add_argument("--upscaler-batch", type=int, default=8)
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dog-conf", type=float, default=.25)
    parser.add_argument("--track-high-conf", type=float, default=.5)
    parser.add_argument("--track-new-conf", type=float, default=.6)
    parser.add_argument("--track-min-hits", type=int, default=3)
    parser.add_argument("--track-buffer-seconds", type=float, default=3)
    parser.add_argument("--track-link-seconds", type=float, default=6)
    parser.add_argument("--track-reconnect-seconds", type=float, default=15)
    parser.add_argument("--track-presence-seconds", type=float, default=3)
    parser.add_argument("--track-presence-ratio", type=float, default=.05)
    parser.add_argument("--track-clip-presence-ratio", type=float, default=.03)
    parser.add_argument("--tracker-backend", choices=("motion_color", "ocsort", "botsort", "fasttrack"), default="ocsort")
    parser.add_argument("--distance-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--distance-focal-mm", type=float, default=26)
    parser.add_argument("--distance-dog-extent-m", type=float, default=.65)
    parser.add_argument("--distance-backend", choices=("depth_pro", "pinhole"), default="depth_pro")
    parser.add_argument("--depth-python", type=Path)
    parser.add_argument("--depth-weights", type=Path)
    return parser


def validate_arguments(args):
    if not args.serve and (args.input is None or args.output is None):
        raise ValueError("--input and --output are required")
    if any(size < 32 or size > 2048 or size % 32 for size in (args.imgsz, args.breed_imgsz)):
        raise ValueError("Model input sizes must be multiples of 32 between 32 and 2048")
    if not 1 <= args.breed_batch <= 8 or not 1 <= args.crop_upscale <= 4:
        raise ValueError("Breed batch must be 1–8 and crop upscale limit must be 1–4")
    if not 1<=args.breed_stride_frames<=60:
        raise ValueError("Breed stride must be 1–60 frames")
    if not 1 <= args.detect_stride_frames <= 4:
        raise ValueError("Detection stride must be 1–4 frames")
    if not 1 <= args.render_threads <= 16:
        raise ValueError("Render threads must be 1–16")
    if not 64 <= args.upscaler_tile <= 256:
        raise ValueError("Upscaler tile must be 64–256 pixels")
    if not 1 <= args.dog_batch <= 16 or not 1 <= args.upscaler_batch <= 8:
        raise ValueError("Dog batch must be 1–16 and upscaler batch 1–8")
    if not 0 <= args.track_link_seconds <= 10:
        raise ValueError("Track linking window must be 0–10 seconds")
    if not 0 <= args.track_reconnect_seconds <= 30 or not 0 <= args.track_presence_seconds <= 10 or not 0 <= args.track_presence_ratio <= .1:
        raise ValueError("Invalid identity recovery/presence settings")
    if not 0 <= args.track_clip_presence_ratio <= .1:
        raise ValueError("Clip presence ratio must be 0–0.1")
    if not 0 <= args.bark_track_presence_seconds <= 3:
        raise ValueError("Bark track presence must be 0–3 seconds")
    if not 0 < args.dog_conf <= args.track_high_conf <= args.track_new_conf <= 1:
        raise ValueError("Tracking requires ordered low/high/new confidence thresholds")
    if args.track_min_hits != 3 or not 1 <= args.track_buffer_seconds <= 10:
        raise ValueError("Use three confirmation hits and a 1–10 second track buffer")


def serve_forever(parser, args):
    """Warm worker loop: one model load, then one job per stdin request."""
    import gc
    import torch
    if __package__:
        from .serve_loop import serve
    else:
        from serve_loop import serve
    if not args.device.startswith("cuda:") or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU inference is required.")
    if args.distance_enabled and args.distance_backend == "depth_pro":
        raise ValueError("Warm workers do not support Depth Pro distance.")
    timings = {}
    models = load_models(args, timings)
    warm_up_models(models, args, timings)
    if args.video_encoder == "h264_nvenc":
        nvenc_available(args.ffmpeg)

    def handle(argv):
        job = parser.parse_args(argv)
        try:
            validate_arguments(job)
            if job.serve or job.wait_for_gate:
                raise ValueError("Nested serve/gate-wait requests are not allowed")
            process(job, models)
            return True
        except Exception as exc:
            emit(error=str(exc)[:240])
            if job.output is not None:
                job.output.unlink(missing_ok=True)
            return False
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    return serve(handle, {"model_load_seconds": round(timings.get("model_load_seconds", 0), 4),
                          "warmup_seconds": round(timings.get("warmup_seconds", 0), 4),
                          "startup_seconds": round(time.perf_counter() - WORKER_STARTED, 4)})


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_arguments(args)
        if args.serve:
            sys.exit(serve_forever(parser, args))
        process(args)
    except Exception as exc:
        emit(error=str(exc)[:240])
        if args.output is not None:
            args.output.unlink(missing_ok=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
