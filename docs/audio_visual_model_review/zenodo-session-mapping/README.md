# Measured session-to-soundtrack mapping

2026-11-07. Dataset: [Dog play pant, Zenodo23806945](https://zenodo.org/records/23806945),
DOI10.5281/zenodo.23806945, CC BY4.0. These development diagnostics match annotated
session audio to the embedded composite-video soundtrack. They do not verify
physical camera/lip synchronization or identify a visible vocalizer.

The reusable CLI is `scripts/measure_dog_session_audio_mapping.py`. It uses the
existing NumPy/SciPy/FFmpeg environment; no framework or dependency was installed.
Both source files are capped512MiB; declared duration and decoded PCM are bounded
(default900seconds, hard maximum1800seconds). Explicit stream indices are required.
FFmpeg accepts only local self-contained media formats/protocols. Inputs, decoded
mono PCM, script, query/control policy and runtime versions are recorded. An absent
stream origin must be supplied explicitly; WAV sample0 is explicitly set to0 in
these runs. Conflicting metadata origins are rejected.

```sh
/opt/venv/bin/python scripts/measure_dog_session_audio_mapping.py \
  --source-video /workspace/av_m3_artifacts/zenodo-23806945/P-03_synchronized_video.mp4 \
  --session-audio /workspace/av_m3_artifacts/zenodo-23806945/P-03-S-P_1.wav \
  --video-audio-stream-index 1 --session-audio-stream-index 0 \
  --session-origin-seconds 0 --output /path/to/new-P-03-diagnostic.json
```

Repeat with P-08 source names for the rejected condition. Outputs must be new files.
The script reports diagnostics only: `accepted_offset_seconds` remains null even
when all queries agree. Separate reviewed assessments bind the actual diagnostic
SHA256 and source SHA256. The assessments are coding-agent evidence reviews,
not independent human annotations or ground truth.

| Condition | Actual evidence | Separate review |
|---|---|---|
| P-03-S-P_1,209s | Five fixed20s queries all+46.35s; correlations.850–.957 versus shuffled.218–.393. Whole-session correlation.949966; distant alternative.219552. | Accept embedded-soundtrack clock mapping for this development recording only: video soundtrack time=session time+927/20seconds.10ms grid resolution; physical AV synchronization unverified. |
| P-08-S-P_1,408s | Distributed offsets span360.19s; whole-session correlation.078379. | Reject full-session mapping; offset stays unknown. |

P08 exploratory follow-up after one strong tail match found8s queries beginning
0,10,20,30,40,50s all match+516.69s, correlations.692–.815. This covers only initial
session content near the end of the composite soundtrack. It is explicitly
exploratory and cannot establish a global offset, final evaluation independence,
or physical camera alignment. Full-session raw waveform matching also failed.

P03 and P08 are camera composites showing the same dog more than once. P03 has
two vertically stacked960x540 views at x480..1439 in a1920x1080 canvas; the inspected
P08 frame has overlapping upper-left/lower-right views. Independently scope views
before tracking. A duplicated view is not another physical dog, and a sole visible
dog is not automatically the sound source.

The raw43,391,278,265-byte ZIP was never downloaded. Its ZIP64 central directory
was read from a131072-byte HTTP206 tail range. Targeted member extraction checked
exact HTTP206 Content-Range, bounded compressed/uncompressed sizes, raw-deflate
completion and member CRC32. P08 transferred41,729,403bytes under45MiB; P03
transferred79,481,105bytes under85MiB. Adjacent provenance records exact ranges,
hashes, member offsets and CRCs. Full-archive MD5 is explicitly **not verified**.
No archive paths were extracted to arbitrary directories.

Validation: seven focused synthetic tests passed, covering known shift with gain/DC,
log-envelope gain/DC invariance, repeated-content ambiguity, reproducible controls,
constant/nonfinite/invalid supports, explicit clock origins and diagnostic-only
acceptance. Both real CLI runs exited0; all five P03 query offsets and correlations
match the earlier exploratory implementation exactly. No training or serving
configuration changed in this mapping work.
