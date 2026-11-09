# Bark results in the existing app

The existing upload → PC processing → processed-video result flow now also returns
bounded bark-candidate intervals. The phone uses its current result card and text
styles. Its colors, navigation, video player, saved connection, bearer token and
Tailscale URL do not change. Older servers and audio-disabled jobs retain the
existing behavior.

The intervals are experimental audio proposals, not calibrated probabilities or
identification of the barking dog. Broad Dog, growl, howl and whimper evidence do
not become bark proposals. Source remains unknown. Times reference the original
uploaded clip's container clock; rendering/VFR conversion and unmeasured physical
audio/video alignment can prevent exact player synchronization. Audio failure or
missing audio does not remove the processed video.

## Isolated runtime

The existing `backend/.venv` contains the API dependencies, while the visual
worker uses another interpreter. Installing audio libraries into either existing
environment is unnecessary. An optional `audio_visual_python` launches the audio
stage in a separately selected CPU Python after the visual worker finishes.
The API process independently validates the returned media clocks and proposals.

`audio_visual_enabled` remains false by default. Without `audio_visual_python`,
the historical inline path remains available for an API environment that already
contains the required audio dependencies. Injected test processors retain priority.
For the existing Windows deployment, select the isolated interpreter explicitly.

No host files, environment, launch scripts, service or VPN were modified by this
implementation. The commands below are a reviewable handoff for the owner, not
commands already executed on the PC. Do not run `backend/configure.py`: it can
overwrite the existing detector/breed configuration.

1. Use a new environment for optional dependencies. Python3.11 and the versions in
   `backend/audio-visual.requirements.txt` match the Linux experiment. Windows
   package compatibility still needs native verification. For example:

   ```powershell
   py -3.11 -m venv .\backend\.audio-venv
   & '.\backend\.audio-venv\Scripts\python.exe' -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
   & '.\backend\.audio-venv\Scripts\python.exe' -m pip install -r .\backend\audio-visual.requirements.txt
   ```

   These are optional downloads for the isolated environment, not an instruction
   to upgrade an existing training or serving environment. They were not run on
   the host. No TensorFlow dependency is introduced.

2. Place the already-reviewed `Cnn6.pth` locally. Its expected SHA256 is
   `8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275`.
   No worker downloads a checkpoint. Copy `audio-visual.panns.example.json` to a
   separate local audio configuration and replace only its checkpoint placeholder
   with the actual absolute path. The generic experiment configuration under
   `configs/` contains Docker paths and is not a Windows deployment configuration.

3. Make `ffmpeg` and `ffprobe` available on the server's PATH. Both the API's
   independent media validator and the isolated audio Python need these tools.
   The visual renderer's bundled FFmpeg executable alone does not supply FFprobe.
   Run the read-only preflight from the repository root:

   ```powershell
   & '.\backend\.audio-venv\Scripts\python.exe' -m backend.audio_visual.preflight --config 'C:\ABSOLUTE\PATH\audio-visual.local.json'
   & '.\backend\.venv\Scripts\python.exe' -c "import shutil; print({'ffmpeg': bool(shutil.which('ffmpeg')), 'ffprobe': bool(shutil.which('ffprobe'))})"
   ```

   Preflight verifies the local model hash, actual model loading, optional package
   versions and both tools. It writes no config, runs no training and makes no
   network request. It does not certify the phone, VPN or GPU visual pipeline.

4. Preserve the existing server configuration and add this fragment using the
   actual paths. Keep its existing token, model paths, Tailscale settings and
   inference parameters; do not replace the whole file with this fragment:

   ```json
   {
     "audio_visual_enabled": true,
     "audio_visual_python": "C:/ABSOLUTE/REPO/backend/.audio-venv/Scripts/python.exe",
     "audio_visual_config": "C:/ABSOLUTE/PATH/audio-visual.local.json"
   }
   ```

   Revert `audio_visual_enabled` to false to restore audio-disabled jobs. A running
   service must load the new code/config during an owner-controlled idle restart;
   no serving or training job was restarted here. Update/reload the existing app
   through its normal development/build workflow. No cloud build or publication
   has been performed.

## Resource and lifecycle limits

The same single job executor owns visual and audio stages; audio inference is CPU
only. The optional worker inherits a minimal environment without the API token or
cloud variables. Model output is private job-local IPC capped at32MiB, with
bounded event/window counts. It is removed on success/failure/cancellation;
only approved result sidecars share the existing job TTL and deletion behavior.
No profiles, enrollment, persistent animal identity, face model or lip classifier
is activated in the app pipeline.

The example's128MiB PCM cap accommodates typical five-minute48kHz stereo audio;
unusually high rate/channel inputs can exceed it and yield unavailable audio
results while the video remains available. Server upload/duration limits still
apply. The app displays only a bounded chronological subset of bark intervals
and reports truncation separately from the total count.

Worker cancellation/timeout stops its owned process group on Linux and uses
`taskkill /PID <owned pid> /T /F` on Windows. Windows pipe draining uses bounded
reader queues instead of POSIX selectors. If a Windows parent already exited,
taskkill may not discover surviving descendants; reader joins remain bounded, so
this is not a hard process-tree wall-clock guarantee. No global process kill is
used. Actual native Windows behavior was not tested in the Docker container.

## Verification scope

`backend/tests/test_av_worker_runtime.py` exercises real Linux subprocess IPC,
byte limits, timeout/cancellation and portable threaded pipe draining. The Windows
taskkill command is checked with a mock, not on a Windows host. Backend API tests
cover feature-disabled compatibility, authentication, result preservation, source
binding, exports and cleanup. The parent integration report records the actual
pretrained audio upload test separately from its test visual renderer.

Phone/Tailscale connectivity, real CUDA/breed rendering and a native app build
remain owner-device checks. Use development footage for setup. The owner's
`test_video` benchmark is not used for new tuning by this integration work.


## Optional per-dog hypotheses (2026-11-09)

The [experimental matching handoff](../docs/bark_matching_demo/README.md) adds
`bark_attribution_enabled: true` alongside the existing audio flag and an explicit
`bark_matching` model configuration. Both default off. Use
`audio-visual.matching.example.json`, keep TF isolated, and retain existing
credentials/visual settings. Source IDs remain unknown; separate suggestions are
unconfirmed and scoped to this video. Native app source version is 1.0.3/code4;
APK build and host activation have not happened. The real API smoke ran all models
and abstained on both intervals. Do not describe it as validated attribution.
