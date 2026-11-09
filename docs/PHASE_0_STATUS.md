# Phase 0 validation status

Prepared November 4, 2026. This file records actual execution, not future promises.

## Implemented

- Pinned Codex CLI 0.166.0 container image and hardened Compose configuration.
- Standard-library sanitized current-working-tree snapshot with SHA-256 manifest.
- Named-volume golden/work/home/Python separation and fresh baseline Git history.
- Host-only creation/start/reset/export scripts and no-host-mount export helper.
- Internal agent network, HTTPS public-destination allowlist proxy.
- Host container inspection plus in-container non-destructive isolation checks.
- Root agent instructions, complete architecture handoff and startup documentation.

## Initial checks

- Docker Desktop was started; Linux engine responds.
- Image `animal-vocalization-codex:phase0` built successfully.
- Docker Compose configuration validates.
- All new PowerShell scripts parse successfully.
- Final root test suite: 87 tests, successful, 1 skipped (Windows symlink permission).
- New snapshot/network-policy/bootstrap subset: 9 tests, successful, 1 skipped
  on Windows; all 9 passed without skips inside Linux.
- Backend tests with `backend/.venv/Scripts/python.exe`: 98 tests, successful,
  15 skipped for unavailable ML dependencies. The root Python environment lacks
  FastAPI, so its backend API discovery failed; no environment was changed.
- `git diff --check` passes.

## Final execution checks

- Snapshot import and per-file SHA-256 validation succeeded: 71,967 source files,
  approximately 4.52 GB included bytes; 23 excluded entries (directories summarized).
  Exact final byte counts and per-file hashes are in each snapshot manifest.
- Golden and writable named volumes initialized; fresh sanitized Git baseline.
- All 13 live isolation/network checks passed, before AND after workspace reset.
- Reset test removed a work marker and preserved independent home/Python markers;
  temporary markers were removed after testing.
- Codex reports `codex-cli 0.166.0`; login help supports `--device-auth`.
- Login status: **Not logged in**, intentionally. Owner browser/device login and
  real authenticated Codex conversation remain pending.
- Optional isolated GPU visibility probe: NVIDIA GeForce RTX 4090, 24,564 MiB.
  No CUDA PyTorch inference test was run.
- Full export script succeeded; review archive:
  `C:\Work\Classes\Animal_Vocalization\outputs\codex_exports\codex-work-20261104-225931.tar.gz`
  (4,185,324,746 bytes). It predates the final small documentation/tooling sync
  below; it is an export smoke-test artifact, not the final handoff revision.
- Initial live import uncovered older-Python tar-filter incompatibility; replaced
  with explicit regular-file/path extraction and regression-tested it.
- Initial agent startup uncovered Windows CRLF shebang incompatibility; Dockerfile
  now normalizes the trusted entrypoint. Rebuild/start/isolation then passed.
- Windows script policy blocks direct `.ps1`; tested using per-process Bypass.
  README gives process-scoped setup; no machine/user policy was changed.

No audio/visual model installation, training or production integration is included
in M0. Mobile code/configuration and live backend token were not modified.

The sandbox snapshot is a point in time, not live sync. Final owner-tooling/docs
corrections are synchronized once during setup before the first agent session,
with manifest hashes updated and a clean baseline Git revision. Subsequent host
changes are not automatically copied. Never execute agent-modified host-control
files on Windows without reviewing them.

## Preserved boundaries / known limitations

- Existing mobile working-tree changes preserved. Live host service/config/token
  unchanged; live config excluded. Owner-coordinated API token rotation recommended.
- Source/data/model/media currently in the project can be included; external E:
  datasets, Windows environments, original Git history, generated native builds,
  logs/runtime/outputs, archives and symlink targets are intentionally excluded.
- Fresh baseline is not the original commit graph or a complete host backup.
- CPU environment by default; Linux ML dependencies need separate installation.
- No guarantee against kernel/container/GPU escape or credential theft within the
  agent. Auth cache belongs to Codex inside its home volume and is sensitive.
- Disk limits and complete secret detection are not guaranteed.
- Generated agent outputs must be reviewed before applying them to the host.