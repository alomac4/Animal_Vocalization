# UTA canine audio and audio-visual resources

Research date: 2026-11-07. Metadata/source inspection only; no audio, videos,
weights, training, dependency installation, remote inference, registration or
contact with researchers. This document does not change serving or acquisition
policy. The institution is **The University of Texas at Arlington**, specifically
Kenny Zhu's Arlington Computational Linguistics Lab (ACL2), not UT Austin or
UT Dallas. The [official lab site](https://redgiant.uta.edu/index.html) confirms
the affiliation.

## Best dataset match for a future dog detection head

[Barkopedia Dog Vocal Detection](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia-Dog-Vocal-Detection)
is the closest match. Its card describes approximately 7,500 seconds of strongly
timed audio, over 9,000 seconds of weak labels and 24 hours unlabeled; negative
examples include visible non-barking dogs. Strong TSV rows contain filename,
onset, offset and `dog`/`dog_noise`. A target is a contiguous run of barks;
`dog_noise` denotes overlap with environmental noise/speech. It is not a
per-individual mouth/audio attribution label. The repository exposes strong,
validation/test, weak and unlabeled folders. HF displays a total6.5GB; its547-row
auto-viewer does not describe the full training collection.

Pinned HF revision: `5bb31379ec45e80a33b690f683bda07684671201`. The inspected
README/card metadata has **no license declaration**. The challenge website's MIT
license cannot establish rights for this separate dataset or original internet
recordings. Acquisition remains pending that specific rights review; no full
6.5GB download is appropriate for the current bounded pilot. If a detector needs
adaptation later, inspect a small rights-cleared strong-label subset first,
preserve original bark-sequence semantics, and group split by original
video/channel/session where metadata permits. No ready trained detection-head
checkpoint was verified in the official challenge repository.

The [official Barkopedia repository](https://github.com/UTA-ACL2/Barkopedia),
pinned `ef8da9155e101cb76d4ee260bebb4d4fde4c2a1d`, is the competition website:
README, HTML, images and MIT LICENSE. It links eight tasks; it is not a released
baseline-model implementation. Its2025 competition registration schedule is
historical and does not prevent reading public metadata. No account was created.

## DogSpeak and identity labels are different resources

[DogSpeak](https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset), revision
`34c9047dcff6744700ce772d6acb313884ba8b14`, declares77,202 bark sequences from156
dogs across5breeds, with dogID, sex and breed metadata. HF lists3.83GB. The dataset
card explicitly licenses it **CC BY-NC-SA4.0**; its non-commercial/share-alike terms
must be considered for any intended use. It supports canine representations and
identity work, not direct source selection among visible dogs. Its card warns
of dog overlap with the lab's age-transition dataset. Folders `dog_7a`/`dog_7b`
are a file-count partition of the same dog in the current card; they must not
become independent identities or cross-split examples merely from the names.

[Barkopedia Individual Dog Recognition](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia_Individual_Dog_Recognition_Dataset),
revision `b6682b12d582c3741907368a5c3ec46c1dee37d6`, separately declares MIT in its
card,8,924 clips across60dogs (7,137training;1,787test with hidden challenge labels),
and HF lists433MB. This license declaration must not be propagated to the vocal
detection task. Identity datasets and positive bark excerpts alone do not supply
negative continuous audio needed for reliable bark/non-bark detection.

## Dog2vec: pretrained canine encoder, not a turnkey bark detector

The [Dog2vec paper](https://www.isca-archive.org/interspeech_2025/li25o_interspeech.pdf)
is a Shanghai Jiao Tong/UTA collaboration. It studies a HuBERT-based canine
representation, including downstream sound-event tasks. The paper's detection
results are author measurements, not reproduced here. Its cleaning pipeline used
AudioSep and an adapted DCASE detector; that does not make automatically cleaned
barks trusted source/enrollment/evaluation labels in this project.

The author-linked [code repository](https://github.com/fispresent/dog2vec), pinned
`ec01742028c187fd60908bdea35c9d491fa6673b`, provides `extract_feature.py` using
fairseq's checkpoint loader and encoder `extract_features`. It exposes frame
features, not a bark probability/onset-offset detection head. The inspected tree
has no LICENSE file. The linked [Zenodo checkpoint](https://zenodo.org/records/15494042)
explicitly declaresCC BY4.0 and contains `dog2vec_130k_9.pt`, exactly
1,135,553,458bytes, upstreamMD5 `ca1c5a73388858e57b7a0c4ce691d315`. This exceeds a
small inference comparison and would consume a large part of the existing2GB
acquisition budget. Fairseq loading, pickle compatibility, code-license scope and
an isolated dependency environment need review before execution. Do not insert
its example directly into the current Torch environment. No official dog detector
head was verified alongside the encoder. At inspection, HF public model listings
for `ArlingtonCL2` and `UTA-ACL2` returned no model entries; this does not prove no
checkpoint exists elsewhere.

## Especially relevant: a new UTA active-barker benchmark and code release

[Audio-Visual Dog Identification and Tracking in Real-World Videos](https://arxiv.org/abs/2610.21011)
(v1,14October2026) comes from the UTA REU collaboration. Its manual benchmark has
46usable videos/213bark events, including multiple dogs and off-screen events.
The described visual method uses frozen **ImageBind** features plus logistic
regression, averaging four chronological pairs from eight sampled frames. It is
not an anatomical mouth-landmark detector or explicit mouth/audio synchrony model.
The paper's single-candidate events are not a valid shortcut for this project's
mandatory-abstention policy; training based on approximately one visible dog is
weak supervision, never independently trusted vocalizer truth. The published
73.3% multi-dog top1 result concerns90events and is not our measured performance.
Reported hardware is an RTX PRO6000Blackwell; no inference-speed result here.
These observations come from the [full paper](https://arxiv.org/html/2610.21011v1).

The linked [official release](https://github.com/UTA-ACL2/dog_av_id_tracking), pinned
`06ac6b00e7c8c744daee8a4d588f8b96337a7c29`, contains tracking, scoring, fusion and
CVAT evaluation scripts. The non-truncated recursive GitHub tree inspected here
has **no license file, raw benchmark annotations, benchmark media collection,
feature arrays or actual model checkpoints**. Its `checkpoints/README.txt` and
`config.example.env` require external model files and local video/annotation roots.
The only video listed is a24,072,686byte rendered demo, not the released benchmark.
No separate download link for the benchmark was located in the inspected files.
Do not treat the demo, predictions or evaluation code as source-labeled truth.

There is a release/documentation mismatch: top-level README says **VideoMAE**;
`01_visual/predict_active_barker.py` says **ImageBind**, and the paper also describes
ImageBind. The script points to an external
`vision_only_processed_plus_random1000_weight025_final.joblib` classifier. That
file is not included in the inspected tree. Its code/weight rights and pickle
provenance would need independent review. The paper's CC BY-NC-SA license does
not automatically license the missing dataset, third-party encoder or repository
code. This is a highly relevant methodology and benchmark lead, not yet a usable
locally released mouth model or data acquisition. No code was copied or executed.

## Implication for the general-animal → dog-bark pilot

Reuse the existing PANNs/YAMNet general animal/dog evidence and expose bark-specific
class evidence as the first dog stage. A trained dog-specific head is optional;
there is no need to wait for its training to test visual synchrony. A strict hard
first-stage species gate can suppress quiet or unusual barks, so record general
and bark evidence separately and evaluate cascade misses. No calibrated species
or bark probabilities should be inferred from raw pretrained scores.

Use the UTA detection data as the first future adaptation lead if bark proposals
are the limiting stage. The audio datasets cannot alone validate which of several
visible dogs barked. Pursue the46-video AV benchmark's public availability/rights
before requesting fresh collection, while keeping a small manually reviewed
original-video pilot as a fallback. Do not expand into emotion/semantic claims:
panting/yawning/silent-mouth negatives are needed only to falsify the barking cue.
The owner's priority remains approach effectiveness and cost, not universal dog
behavior or language understanding.

Documentation-only review: source endpoints and API metadata inspected, no
runtime tests applicable. No license accepted and no source contacted.
