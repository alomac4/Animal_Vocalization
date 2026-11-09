# Dog pilot: research decisions and implemented audio cascade

Date: 2026-11-07. Three parallel research agents examined mouth models, UTA audio/
audio-visual resources and local pilot inputs; the primary agent reviewed the
findings, implemented offline audio routing and ran a real pretrained mouth-model
compatibility smoke. Other animals and behavior interpretation remain deferred.

Follow-up tests on the owner-supplied Zenodo dataset are in
[the fixed audio baseline](zenodo-audio-baseline.md):29combinedBark/yelp events
all overlap pretrained proposals, but boundaries remain broad. No audio training
is justified for coarse proposals. Real camera controls expose detector/ROI gaps;
a960input test increases prediction coverage at measured extra CPU cost.
The [author-sheet follow-up](dogflw-anatomy-followup.md) now supports schema
indices38/41for predicted upper/lower lip separation. This does not verify
visibility, physical mouth opening or visible-source accuracy.

## Audio: general -> dog -> bark

`backend/audio_visual/dog_bark.py` uses actual AudioSet machine IDs from the loaded
model's class map. General animal/dog/cat/bird evidence remains multilabel. The dog
branch recognizes separate pretrained Bark/Bow-wow, Yip, Howl, Growling and
Whimper(dog) scores. Only Bark/Bow-wow can form a bark candidate; a dog label or
other call does not prove barking. Explicit call evidence can keep the dog branch
eligible despite a weak Animal/Dog parent score. Unknown broad animals are not
classified as other mammals by exclusion.

Both stages currently share existing PANN/YAMNet outputs: no second encoder
forward and no trained specialist. A future dog-specific head can replace the
refinement stage if it improves the pilot. Raw scores and initial .2/.3 routing/
bark settings are uncalibrated; mouth/source identity is never assigned here.
No serving schema, default feature flag or existing category behavior changed.

Inspect an existing completed run without loading a model or reading source media:

```sh
/opt/venv/bin/python scripts/inspect_dog_bark_hierarchy.py \
  --run /path/to/completed-pretrained-run \
  --output /path/to/new-hierarchy-report.json
```

Actual cache inspection over30 existing validation recordings:930 native SED
windows,166 dog-eligible and88 bark-candidate windows. These are diagnostic counts,
not event counts or bark accuracy: existing DESED Dog labels do not resolve call
type. The report binds all source/run/class-map hashes and original sample bounds.
No test labels were used or thresholds tuned. See dog-bark-hierarchy-smoke.json.
A mixed root-directory enumeration initially included non-run files and failed
before report publication; the corrected run uses explicit validation manifest IDs.
A real CLI run succeeded and a repeat correctly refused to overwrite its report.

## What the research changes

- [Mouth models](dog-mouth-research.md): DogFLW-derived localizer+46-point models
  have explicit CC BY-NC4.0 weights;28.8MB total. Both actually ran in existing
  isolated TensorFlow2.15.1 without installing dependencies. The one-frame overlay
  is only qualitative plumbing evidence. Upper/lower mouth index semantics remain
  unverified, and no mouth-motion sequence was inferred. SuperAnimal has actual
  jaw keypoints but adds a toolbox/terms; ordinary AP-10K lacks jaw aperture points.
- [UTA](uta-dog-audio-research.md): Arlington's Barkopedia strong detection set is
  the first adaptation lead. Its specific license still needs clarification;
  DogSpeak and Dog2vec are distinct resources with different tasks/terms. The new
  audio-visual paper directly matches the goal, but a ready licensed benchmark/
  checkpoint release was not verified. Do not mistake demo/code for labeled data.
- [Local inputs](dog-pilot-input-inventory.md): original dog video and trained
  detector exist. Video has12AACstreams, so select/record one before synchronization
  evaluation. Sampled JPEGs do not substitute for adjacent original frames. Current
  runtime is CPU-only, and no source-attribution truth or measured AV offset exists.

## Next experiment

Use a short original-frame sequence with the existing detector/crop ownership,
selected audio stream and explicit original clocks. Run face/landmark localization
in the isolated process and manually review mouth ROIs before claiming anatomical
motion. Compare local mouth motion with whole-head/body motion and shifted/shuffled
bark audio. Panting, yawning, eating and silent opening serve as confounder
negatives, not extra behavior labels. Keep uncertain/occluded/off-screen sources
unknown. Measure stage costs and attribution separately; no new training is
required simply to test this hypothesis.

## Verification and resource changes

Six hierarchy tests pass, including low parent/high Bark, non-bark dog calls,
simultaneous species, actual PANN/YAMNet class-map orders, invalid scores and
permanent no-enrollment behavior. Full backend suite:332 tests successful,4 optional
model skips (exit0); log /tmp/av-dog-research-backend.log. Existing root/mobile code
unchanged, no new phone/GPU test claim.

Real localizer/landmark invokes .018084s/.109096s; full one-frame check4.022737s,
including two isolated process startups. Not FPS or end-to-end dog-vocalizer speed.
Model files and full license retained locally; no new packages/framework upgrades,
training, host config changes, publication or raw owner-image commit. Detailed
acquisition hashes and actual output metadata are separate JSON audit records.
