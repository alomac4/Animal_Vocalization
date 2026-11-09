# Approach 2 local handoff rules

This instruction file was written by the host transfer, not imported from Docker.

- Read WORKSPACE_APPROACH_2.md before making changes or running code.
- Work only on this separate Approach 2 copy. Do not overwrite Approach 1.
- Do not run exported host-control, installation, model-loading or serving scripts
  on Windows without review. Agent-produced research code is not trusted merely
  because it has a Git commit or a matching transfer hash.
- Keep secrets and live local configuration outside version control. No automatic
  production activation, service restart, token change or large download.
- Keep experimental features opt-in and preserve unknown/abstention behavior.
- Do not treat breed compatibility as verified individual vocalizer identity.
- Research artifacts outside the project remain in Docker; do not reset/delete
  the work volume. Review the external artifact inventory before claiming backup
  completeness, deployment readiness or reproducibility.
- Do not execute tests in this folder on the host until the relevant code and
  imports have been reviewed. Use the existing isolated sandbox for research runs.
- This is a fresh independent Git history with mobile tracked directly; no
  unrelated-history merge or nested mobile .git import.