# Desktop inference workbench

## Scope

The local FastAPI server serves a dependency-free desktop testing client at `/ui`.
It is a browser workbench, not a separately packaged executable, and it uses the
same authenticated job API as the mobile client. No cloud endpoint, Electron
runtime, package installation, model download, server start, or production
activation is performed by the workbench source.

## Testing and inference workflow

1. Start the reviewed Approach 2 server deliberately using the private local guide.
2. Open `http://127.0.0.1:8002/ui` on the same PC.
3. Enter the API token. It is sent only in the `Authorization` header and retained
   in `sessionStorage` for the current tab session.
4. Review the active model, compute device, detection scope, model-file readiness,
   audio/matching mode, distance mode and published server limits.
5. Select an MP4, MOV or WebM file. The browser preview and duration check happen
   locally; preview success is not model/media compatibility proof.
6. Optionally add a run label, then run inference. Upload and server processing can
   be canceled; cancellation aborts the upload when applicable and deletes the
   temporary server job when a job ID exists.
7. Review the processed video, bark timeline, experimental suggestions, paired
   acoustic/depth estimates, timings, dog statistics, uncertainty report and the
   run checklist.
8. Download the processed video, public JSONL/CSV events, or a workbench JSON report.
   Delete the result when finished or start another run; both actions remove the
   prior temporary job before continuing.

## Report and history privacy

The JSON workbench report has schema `desktop_inference_workbench_v1`. It contains
only the public job payload, nonsecret `/health` fields, optional run label, selected
file name/size/type/browser duration and explicit warnings. It does not contain the
token, uploaded bytes, raw model windows, internal paths, crops, embeddings, depth
sidecars or private tracking evidence.

The comparison table stores at most 20 summaries in JavaScript memory for the
current tab. It is not written to `localStorage`, uploaded, or restored after the
tab closes. Clearing history does not delete server jobs; result deletion and
"Analyze another" explicitly use the authenticated job deletion endpoint.

## Interpretation boundaries

- Visible dog boxes are candidate tracks, not proof of which dog barked.
- A suggested dog is an experimental, unconfirmed hypothesis.
- Breed compatibility cannot establish individual identity.
- Bark timestamps can have millisecond display precision without millisecond model
  accuracy.
- Depth Pro and bark-level distance values are uncalibrated agreement evidence, not
  safety measurements.
- An unavailable analysis is not equivalent to zero barks or zero dogs.

## Focused validation

Static UI/API contract tests verify strict response headers, absence of embedded
credentials, header-only authentication, cancellation/deletion plumbing, report and
export controls, readiness flags and processing-time publication. JavaScript syntax
is checked separately. These tests do not run real models or establish inference
accuracy; a deliberate real-model smoke and browser QA remain separate owner actions.
