# Approach 2: isolated audio-visual research copy

## Windows build/deployment follow-up

The preservation notes below describe the original transfer, not current build
status. A separate personal-test APK, isolated server/audio/TF environments,
explicit opt-in local config and a full model inventory have since been prepared.
Start with `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_PIPELINE.md`
and `C:\Work\Classes\Animal_Vocalization_Approach2\docs\APPROACH_2_VALIDATION.md`.
The APK now has a distinct package ID; phone testing is still outstanding.
The existing Approach 1 CUDA interpreter is reused without package changes;
no unrelated-history merge or live-credential migration was performed.

This folder is separate from Approach 1 at
`C:\Work\Classes\Animal_Vocalization`.

## Provenance

- Source: stopped Docker work volume `animal-vocalization-codex-work`, project
  `/workspace/Animal_Vocalization`.
- Export: `codex-work-20261108-204713.tar.gz` in Approach 1's
  `outputs\codex_exports` directory. It captures committed AND uncommitted files.
- Last observed Docker commit: `607e33c` (offline semantic breed compatibility).
- Original Docker Git metadata/history remains in the export; it was deliberately
  not installed as runnable local Git configuration/hooks.
- This local folder has a fresh, independent Git repository on `approach-2`.
  It is NOT a worktree or a branch sharing ancestry with Approach 1.
- `mobile` is an ordinary tracked directory here. Approach 1 still has a separate
  nested mobile repository. Do not directly merge these repository layouts.

## What was and was not transferred

The source import included 72,290 regular files (approximately 4.52 GB), with
per-file hashes recorded in the adjacent review folder. Shared initial data,
weights and model files can be present; their licenses still govern use.

Excluded: original Git metadata, snapshot metadata, credentials/local configs,
environments, node_modules, generated native projects, runtime/logs/output caches,
and links. Agent-written PowerShell launch/build scripts, Docker configuration
and agent instructions were moved to the adjacent review quarantine. They were
not executed or silently replaced with Approach 1's host-specific scripts.

Important research artifacts also exist OUTSIDE the project directory in the
Docker work volume: `av_m1_artifacts`, `av_m2_artifacts`, `av_m3_artifacts`,
`uta_breed_artifacts`, `uta_breed_full_artifacts`, `bark_matching_demo`, and
`android_build_toolchain`. Those directories remain intact in Docker, with a
separate inventory in the review folder. The approximately 49 MB reviewed-delivery
ZIP is backed up there, but is not extracted or executed. Large training arrays,
datasets, toolchains and all dependency environments were not duplicated.

## Safety and next steps

- This is a preserved research handoff, not an approved Windows deployment.
- Import/hash verification is not code review and does not validate model claims.
- Research status/results in `docs/IMPLEMENTATION_STATUS.md` are Codex's recorded
  results; they have not been independently rerun on Windows in this transfer.
- No backend service, training process, token, Tailscale setting or Approach 1 APK
  was changed. No Approach 2 APK was built by this transfer.
- The app configuration currently uses the SAME package ID as Approach 1. Do not
  install an Approach 2 APK expecting side-by-side apps until package/name changes
  are deliberately made and tested.
- Docker/Linux paths in example configs need review. Do not copy the live server
  token/config or run `backend/configure.py` as an automatic setup step.
- Do not open this code as a trusted IDE workspace or run dependency lifecycle,
  build, model-loading or server scripts until reviewed. Continue execution tests
  inside the hardened sandbox first.
- Keep sandbox host-control commands in the original Approach 1 folder. Starting
  Docker there resumes Approach 2's Docker files, not this local copy.
- Future Docker changes are not live-synchronized. Pause, export to a NEW review
  folder, compare with this imported revision and apply only reviewed changes.

See `C:\Work\Classes\Animal_Vocalization_Approach2_Review\WORKSPACE_GUIDE.md`
for the folder map, backups and comparison commands.