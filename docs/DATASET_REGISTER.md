# Audio-visual dataset and model register

2026-11-05: no external data, model weights or class maps acquired in M1.

| Resource | Provenance / rights | Decision |
|---|---|---|
| Generated PCM click fixtures | Created in tests from integer sample values; no external recording or animal labels | Timing tests only; temporary directories cleaned |
| Generated VFR solid-color MKV | Created by installed FFmpeg lavfi/FFV1; no source recording | Original-clock tests only; temporary directory cleaned |
| Owner videos / review artifacts | Existing availability does not establish consent or trustworthy labels | Not ingested; manual labels and rights review needed |
| PANNs / YAMNet | Plan references only; revisions, checkpoint licenses, class maps and sizes not verified in this session | Acquisition blocked pending review/approval |

Before acquisition record exact source/revision, license text/hash, upstream media
rights, compressed/expanded sizes, annotation semantics and grouped split IDs.
Model code, weights and source media require separate decisions. No research
reference in the plan grants download or shipping permission.

## M1 approved acquisition continuation, 2026-11-05

The owner confirmed plan approval; this supersedes the permission-pending entries
above. See `audio_visual_m1/acquisition.json` for actual bytes/hashes/revisions,
`audio_visual_m1/ESC10_ATTRIBUTION.md` for individual audio credits, and the adjacent
README for the compatibility/license decisions. PANNs code MIT, checkpoint CC BY
4.0; YAMNet code Apache 2.0, artifact-specific weight redistribution remains
unconfirmed; weights are local pilot artifacts, not bundled for shipping.

Acquired 32 ESC-10 clips from official fold 5 (CC BY 3.0), 14,113,408 audio bytes.
Only dog/rooster/rain/clock are included; no new label annotations were invented.
Clip labels are not exhaustive source labels or precise event intervals. Official
fold/source IDs retained; no tuning on pilot fold. Barkopedia remains unavailable
for ingestion due to absent license grant, not absent general owner approval.

## Autonomous M1/M2 continuation, 2026-11-06

DESED public evaluation (Zenodo4560759, CC BY4.0) resolved the small strong-label
pilot acquisition. Source license/uploader TSVs, exact official labels, pinned
mirror provenance and source hashes are committed under audio_visual_m1. 20test
clips +30validation clips, original audio80,617,000 bytes total. Source groups and
hashes are disjoint; animal/session/pretrained-model independence stays unknown.
The official dataset grant and clip-specific CC reuse declarations were checked;
code MIT was not substituted for media rights. Full primary audio archive not
independently byte-compared with the mirror.

PANNs native SED checkpoint327,428,481 bytes: Zenodo3987831 CC BY4.0; original
checksum and SHA verified, local weights_only loading. Actual training not run.

Supplementary M2 Koi dataset from Zenodo7322821, CC BY4.0 metadata/manual labels,
original Pixabay source media under separately described terms. Native video4.1MB,
32publisher crops +ZIP metadata about2.9MB range transfer, no full archives.
Attribution/provenance and non-pixel metrics retained under audio_visual_m2.
No dog-tracking generalization follows from this one-source, non-dog probe.
Torchvision MobileNetV3small research comparator10,306,551 bytes hash verified;
existing framework retained. Dataset/model source rights do not grant redistribution
of upstream ImageNet/Pixabay media; no such pixels are bundled or published.


## 2026-11-06 trained-head and integration checkpoint

See [the continuation audit](audio_visual_continuation/README.md). Existing licensed
DESED cached features were reused: 20 train, 10 validation, 20 separate test clips;
no new dataset/model acquisition. Actual trained-head test F1 .05128 failed to beat
the prior .08333 postprocessor and remains disabled. No identity/source/separation
ground truth was manufactured. New profile, synchrony, ledger and separation tests
assert synthetic invariants only.


## Human annotation intake tooling

The local validator described in [the annotation workflow](audio_visual_continuation/ANNOTATION_WORKFLOW.md)
checks declared source/session/household/duplicate groups and original-sample human
reviews. It does not acquire data, compute perceptual duplicates, prove reviewer
correctness, adjudicate disagreement or promote annotations to enrollment. Only
synthetic schema fixtures were used in its 9 tests; no new animal data was labeled.


## 2026-11-06 pretrained detector review

[Primary-source review and actual validation diagnosis](audio_visual_model_review/README.md)
records four alternatives, release sizes and source hashes. No new weights/data
were acquired. Validation-only diagnosis at fixed .2 threshold distinguishes clip
category hits from timing failures; overlap hits are not collar matches. Small
PretrainedSED/EfficientSED weight-license scope is unresolved under plan§13;
DCASE2024 archive CC BY4.0 verified, additional embedding/resource review pending.


## 2026-11-07 dog pilot research and bounded visual-model acquisition

[Dog pilot research summary](audio_visual_model_review/DOG_PILOT_RESEARCH_SUMMARY.md)
records UTA Barkopedia/DogSpeak/Dog2vec and AV source/task/license distinctions.
No UTA audio/video/model acquired. Two DogFLW-derived TFLite artifacts acquired
for noncommercial local research under explicit CC BY-NC4.0 (28,817,372bytes total),
pinned revision/hashes/attribution in dogflw-acquisition.json. Model/license files
remain local. Actual isolated one-frame compatibility passed; no anatomical or
vocalizer ground truth, training, redistribution or commercial clearance claimed.


## 2026-11-07 actual dog temporal pilot

[Sequence/efficiency report](audio_visual_m3/pilot_sequence/README.md): existing
owner video and checkpoints reused, explicit audio stream1,48original frames,
202observed dog crops. Real pretrained face/landmark batches plus algorithmic
motion and sparse-flow comparisons ran without training/newdependencies/downloads.
Locked source snapshot verified; full experiment36.720s. Localization23.782s dense
vs5.109s sparse+flow; predictions and correlations are not ground truth or source
accuracy. No owner media committed, models remain local/noncommercial, temporary
tracklets are not individual identities. Source benchmark access/license inquiry
is a local unsent draft requiring explicit permission before external email.


2026-11-07 owner correction: external emailing/contact declined. Any earlier
local UTA request proposal is cancelled; no email or Gmail draft was created or
sent. Continue with existing local/public assets and owner-provided annotation
paths. No contact permission remains pending.


## Owner-linked Barkopedia activity/environment data — 2026-11-07

Reviewed `ArlingtonCL2/Barkopedia_Dog_Act_Env` at pinned revision
`60a721a7f9477634971f6b3df29dc2a5e56994d8`. MIT dataset-card declaration.
ActualCSV12,480train/500validation rows, columns audio_id/environement/activity;
no bark boundary/source-dog/video-frame annotations or clip-video mapping found.
Audioarchives exist, but no audio/video downloaded. Relevant to deferred context
classification, not a substitute for visible-vocalizer labels. IDs restart across
splits and must be scoped. Metadata hashes/category inventory in
[audio_visual_model_review/barkopedia-act-env-review.json](audio_visual_model_review/barkopedia-act-env-review.json).
This license is not transferred to Barkopedia Vocal Detection or other tasks.


## Supplied audio identity links and CVAT intake

[Reviewed linked datasets](audio_visual_model_review/OWNER_LINKED_AUDIO_DATASETS.md)
separates ActEnv context labels, DogSpeak representations and IndividualDogRecognition
audio identity. Actual latterCSVs7,137train/709validation labels across60dogIDs;
metadata hashes recorded, no audio/video acquired. These are not matched visible
source/video-frame annotations. New CVAT import supports sparse original-PTS review
but successful parsing never makes a source claim trusted or establishes rights.
No external contact occurred.


## Zenodo dog play pant — 2026-11-07

Owner supplied record23806945 (DOI10.5281/zenodo.23806945), CC BY4.0.
Publisher README, metadata, sample ZIP and annotation ZIP acquired with size/MD5
verification.30expert session tables include48Bark/yelp and1294Pant annotations.
The bark/yelp class must remain combined; source-video labels and mouth boxes
are absent. Original dataset collection:30sessions,17participants.
Baseline exploration must group by participant, not randomly split event windows.
Sample video first passed actual pretrained sparse inference; no accuracy claim
without full-session alignment. Full43.4GB raw archive has not been downloaded.
Bounded verified HTTP206 member extraction is being evaluated for selected
session audio and synchronized video only. No license accepted on behalf of
owner, no publication/contact/training. Local research face-modelNC restriction
continues independently of datasetCCBY. See
[audit](audio_visual_model_review/ZENODO_PLAY_PANT_PREFLIGHT.md).

Selected sessionaudio (44.1MBinitialnetwork) and two synchronized video members
(P08compressed41.7MB,P03compressed79.5MB) subsequently acquired with exact206
ranges, byte-size/CRC checks and localSHA256. WholearchiveMD5 not claimable
from partialarchives. P03session1-to-soundtrack mapping+46.35s measured;
P08globalmapping rejected; samephysicaldog appears in multiplecamera views.
No visible-source ground truth inferred. See
[mappingprovenance](audio_visual_model_review/zenodo-session-mapping/README.md).


## AVATAR active-source pilot — 2026-11-08

[AVATAR](https://huggingface.co/datasets/mipal/AVATAR), pinned
`a7f0146ff704799d044133e61137836cacc1c233`, datasetcard CC BY4.0. Attribution:
Choi et al., [What's Making That Sound Right Now? Video-centric Audio-Visual
Localization, ICCV2025](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Choi_Whats_Making_That_Sound_Right_Now_Video-centric_Audio-Visual_Localization_ICCV_2025_paper.pdf).
Published model-assisted HUMAN-verified soundinginstance boxes at sparseframes,
not this project's pseudo-source predictions. YouTube/VGGSound upstream rights
remain unverified for redistribution; sourcevideo media remain localresearch.

A bounded partial-archive subset firstprovided5videos/24referenceframes/30Bark
boxes. Metadata-only survey later verified314JSONmembers across68candidateclips/
61YouTube sources, with30Bark Multi-Entity frames across9sources. Exact206,
member sizes/CRC and localSHA verified; no full1.62GBmetadata/3.79GBvideo archive
download. Trainingfeature preparation selected only the nine Multi-Entity clips
(~7.05MB compressed), reusedexisting TorchVision/YOLO checkpoints, and preserved
source/frame/annotation/crop hashes and disjoint sourcegroups. No test_video use.
Sparse annotations are not dense barkintervals or persistentdogIDs. Nonsource
referencecorrespondence is not independently verified silent-dog truth.
[Evidence/provenance/limits](audio_visual_model_review/active-barker-app-readiness.md),
[100epoch feasibilityresults](audio_visual_m3/active_barker_feasibility/README.md).
The new head is not activated or qualified for app source assignments.
