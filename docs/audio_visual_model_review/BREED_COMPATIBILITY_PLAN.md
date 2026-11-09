# Optional semantic breed compatibility

Owner clarification, 2026-11-08: compare visual and audio breed evidence through
graded semantic compatibility rather than exact top-label equality. This is a
supporting cue for mouth/audio synchrony and bark signatures, not an individual
identity measurement or an independent source confirmation.

## Available components and remaining work

The inspected local visual checkpoint has 130 breed labels. Existing PANN/YAMNet
audio recognition detects dog sounds/barks, not dog breeds. There is currently no
validated audio breed head or production semantic matrix in this pipeline.
The existing visual final-vote label/statistics are not calibrated posteriors.

[DogSpeak](https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset) provides
breed labels for Chihuahua, German Shepherd, Husky, Pitbull and Shiba Inu.
Its pinned card is revision `34c9047dcff6744700ce772d6acb313884ba8b14`.
This is a dataset lead, not a ready integrated audio breed model. Any adaptation
must respect its CC BY-NC-SA 4.0 terms and handle other breeds/mixed dogs as unknown.
No dataset archive or model was downloaded for this comparison implementation.

## Comparison contract

`backend/audio_visual/breed_compatibility.py` accepts named audio and visual
evidence distributions and an explicitly versioned symmetric similarity table.
For supported breed pairs it computes `W = sum(a_i * S_ij * v_j)` and
`K = sum(a_i * v_j)`. Both `W/K` and coverage `K` are returned; the unresolved
mass `1-K` remains visible. A high conditional score with tiny coverage is weak
evidence. No supported pairs yields unavailable, not a mismatch.

Exact canonical labels have compatibility one. Other pairs require explicit table
entries. Missing entries are unknown, not zero. Unknown/mixed labels and omitted
distribution mass remain unresolved. Model numeric class IDs cannot be compared
across models. Only documented spelling/name equivalents are aliases: coarse
Husky and specific Siberian husky remain separate nodes, as do Pitbull and a
particular terrier breed. Two dogs of the same breed receive the same cue; it
cannot resolve their identity.

Table provenance distinguishes a curated prior, measured audio similarity and
synthetic test fixtures. Breed family/taxonomic relationships may inform an
initial reviewed prior, but do not establish acoustic similarity. No real breed
pair values have been asserted. Test values are synthetic arithmetic fixtures.

## Gate before app integration

1. Evaluate an audio breed head with dog/source-disjoint train/validation/test
   splits, negatives, unknown breeds, mixed dogs and recording variation. Any new
   training follows the owner's 100-epoch dedicated-terminal/log instruction.
2. Map label vocabularies explicitly. Estimate and validate graded similarity
   from audio representations or properly symmetrized held-out confusion data;
   raw directional confusion probabilities are not a symmetric semantic table.
3. Obtain appropriate evidence distributions from both classifiers. Do not
   normalize visual vote counts into a claimed calibrated posterior or interpret
   generic Bark confidence as breed evidence.
4. Evaluate fusion with mouth timing/signatures against the same baseline without
   breed evidence, measuring incorrect assignments and abstention as well as
   coverage. Audio breed and acoustic signature features can be correlated;
   multiplying them as independent probabilities would double-count evidence.
5. Enable only behind an explicit serving feature flag after evaluation. Breed
   compatibility must not independently assign a dog, resolve same-breed ties,
   create trusted enrollment or force off-screen sounds onto a visible dog.

The implemented module is offline and disconnected from serving and enrollment.
Seven synthetic unit tests verify its contract; they establish no biological,
acoustic or source-recognition accuracy. Existing app design is unchanged.


## 2026-11-09 experimental integration

The later full-data DogSpeak run supplies a five-way head, with test accuracy
48.968% and no unknown/mixed-breed calibration. The owner explicitly requested
trying an app/server demo. [The opt-in integration](../bark_matching_demo/README.md)
uses a versioned, explicitly unvalidated curated family prior only as supporting
evidence for frozen provisional within-video signature hypotheses. This is not
completion of the production gates above. Unknown/missing category coverage
abstains; exact labels are not required. No source assignment or trusted identity
enrollment is enabled, and real development barks remained unassigned.
