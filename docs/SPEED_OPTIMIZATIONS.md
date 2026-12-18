# Inference speed work — November 22, 2026

Goal: complete each job in at most 1–1.5× the video length. Options and the plan are in
[SPEED_COUNTING_ATTRIBUTION_OPTIONS.md](SPEED_COUNTING_ATTRIBUTION_OPTIONS.md). Nothing here changes the
live server: changes that alter no output are always on; everything else is opt-in and
collected in a new, Git-ignored preset that the owner can choose to start.

## Results

Real models, real job path, temporary job directory (`scripts/benchmark_bark_interval_server.py`),
RTX 4090, the November 22 live bark-interval preset (1280 detector, 960 breed model every 10th
frame, stereo channel scoring, dog-activity gate, attribution off). Ratio = processing time ÷ video
length; warm workers were loaded before the first upload, as on a running server.

| Video | Length | Before | Speed preset | Speed preset + stride 2 |
|---|---:|---:|---:|---:|
| Smoke clip, 360p | 10.0 s | 17.3 s (1.72×) | 7.5 s (0.75×) | 6.1 s (0.61×) |
| `pack.mp4`, 1080p | 29.1 s | 47.8 s (1.64×) | 27.5 s (0.94×) | 21.8 s (0.75×) |
| Long multi-dog test, 720p | 157.7 s | 109.4 s (0.69×) | 68.9 s (0.44×) | 54.4 s (0.34×) |
| `single dog.mp4`, 1080p | 254.0 s | 249.8 s (0.98×) | 141.3 s (0.56×) | 106.7 s (0.42×) |

With experimental matching on (`bark_attribution_enabled`), the 10 s clip went from 33.3 s (3.31×)
to 14.4 s (1.44×) and the 29 s pack clip from 126.4 s (4.34×) to 60.5 s (2.08×); matching itself
dropped from 79.8 s to about 30 s on the pack clip and is now the main remaining cost there.

Output equivalence, speed preset (stride 1): the same detection count, tracked dogs, dog statistics,
bark intervals and attribution decisions as before on all four videos. Only the encoded video bytes
differ (NVENC instead of x264). Stride 2 changes boxes on purpose (see below).

The "before" runs used imageio's FFmpeg 7.1; re-running the unchanged code with the bundled FFmpeg
9.0.2 used by the launcher and the speed runs gave 47.2 s (1.62×) and 238.4 s (0.94×) for the pack
and single-dog videos, so the FFmpeg build does not explain the gains.

Machine-readable reports: `../Animal_Vocalization_Approach2_data/speed_bench/` (outside Git).

## What changed

### Always on (no output change)

| Change | Where | Effect |
|---|---|---|
| Per-stage timing (`stage_seconds` in job JSON; worker `startup_seconds`, `model_load_seconds`) | `jobs.py`, `worker.py` | Measurement only |
| ffprobe decodes with threads when listing frame timestamps | `audio_visual/media.py` | 17.3 s → 2.4 s per probe on the 254 s 1080p video; byte-identical output on four test videos |
| The server reuses one inspection for gate and publication (re-hashes the file each time) | `audio_visual/application.py` | Publication 37.5 s → 5.5 s on the 254 s video |
| Matching reuses the phase-1 audio result instead of decoding and scoring again (item 1) | `jobs.py`, `audio_visual/application.py`, `worker.py`, `worker_runtime.py` | One full audio pass less per matched job |
| Cnn6 windows scored in batches of 32 (item 2) | `audio_visual/baselines.py` | Audio analysis 46.3 s → 23.3 s on the 254 s video at the same 2 threads; scores differ by ≤1.2e-6, events identical |
| One TensorFlow face process per job instead of per batch (item 3) | `audio_visual/dog_face.py`, `bark_attribution.py` | ≈2.2 s saved per extra crop batch; identical landmarks |
| DogSpeak audio model cached per process (re-hashed on reuse) | `bark_attribution.py` | Used by warm workers |
| `YOLO_AUTOINSTALL=false` in visual worker environments | `jobs.py` | Ultralytics can never pip-install at runtime |

### Opt-in settings (server preset)

| Setting | Default | Speed preset | Notes |
|---|---|---|---|
| `preload_visual_models` (item 4) | `false` | `true` | Cold worker loads and warms both detectors while the audio gate runs, then waits for `go` |
| `video_encoder` (item 5) | `libx264` | `h264_nvenc` | Falls back to x264 if NVENC cannot open; reported as `video_encoder` |
| `render_threads` | `2` | `8` | OpenCV threads in the render pass; 1080p resize 3.5 → 1.9 ms/frame, identical pixels |
| `dog_batch` (item 6) | ≤8 | `4` (16 allowed) | Batch 8 changed 2 of 5,055 detections and one matching decision with no speed gain, so the preset keeps 4 |
| `detect_stride_frames` (item 6) | `1` | `1` | 2 = detect every second frame, interpolate boxes; see caveats |
| `warm_workers` (item 7) | `false` | `true` | Persistent visual and audio workers keep models loaded; rejected with Depth Pro distance |

Audio config (`audio-visual.*.json`) additions: `cpu_threads` (default 2, preset 8) and
`bark_matching.face_threads` (default 2, preset 8). Face-model outputs were identical at 2 and 8
threads; face model time fell 2.07 s → 0.59 s per 24 crops.

### Item 8: TensorRT (measured, not recommended)

FP16 dynamic-batch engines were exported to `backend/assets/tensorrt/` with a separate
`backend/.trt-venv` (TensorRT 10.13.3.9, onnx 1.19.1, onnxslim 0.1.65; torch and Ultralytics are
borrowed read-only from the shared CUDA venv through a `.pth` path entry, nothing was installed into
it). pip also pulled unpinned protobuf 7.36.2 and ml_dtypes 0.7.0. On the pack clip the TensorRT
detector was not faster (11.3 s vs 9.8 s for 810 frames: per-frame preprocessing and NMS dominate,
not the network) and it changed results (3 detections, one breed vote, one matching decision). It
can be selected by pointing `inference_python`, `weights` and `breed_weights` at the TRT venv and
engines; the speed preset does not.

## Caveats

- **Stride 2** halves detector work but changes output: boxes on skipped frames are interpolated
  (marked `interpolated` in the private spool), and tracked-dog counts changed slightly (long test
  video 30 → 29 IDs, single-dog video 6 → 5, pack 8 → 8). The tracker is never shown a skipped frame
  (ByteTrack-family trackers drop new tracks on an empty next frame; an earlier version of this
  change produced zero tracks when the bark gate started after frame 0). Validate on reviewed clips
  before enabling.
- **Warm workers** hold about 1–2 GB of GPU memory permanently and keep two extra processes alive.
  Cancellation, timeouts or any failed request kill the worker and start a fresh one; a worker is also
  recycled after 50 requests. Logs: `backend/runtime/warm-visual-worker.log`, `warm-audio-worker.log`.
- **NVENC** output is H.264 constant-quality VBR (`-cq 23`), not byte-identical to x264 CRF 23.
- Matching (opt-in attribution) remains above 1.5× on short 1080p multi-dog clips: about 30 s for
  the 29 s pack clip, mostly DogFLW on up to 512 crops. Lowering `mouth_sampling.total_crop_budget`
  would trade evidence for time.
- Disk: about 9 GB free on C: after the TensorRT venv and engines.

## Switch to the speed preset

Not done automatically. After current jobs finish, stop only the Approach 2 instance and start:

```powershell
& 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\start-approach2.ps1' -ConfigPath 'C:\Work\Classes\Animal_Vocalization_Approach2\backend\server.approach2-speed.local.json'
```

The preset is the November 22 live bark-interval preset (same token, models, thresholds,
experimental audio flags) plus the opt-in speed settings above. The phone needs no rebuild.

## Tests

New: `backend/tests/test_warm_workers.py` (real child process and serve loop), 
`backend/tests/test_speed_options.py` (stride interpolation, encoder fallback, settings, gate
preloading with a real child). Updated: worker runtime (prior result), frame batches, recall
experiments (fake torch gains `cat`).
