# Reviewed audio datasets and the current pilot

2026-11-07. Public metadata/CSV inspection only; no audio/video archive acquisition,
training, researcher contact, account registration or credentials accessed.

| Resource | Verified task/data | Use in this project |
|---|---|---|
| [Barkopedia Dog Act Env](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia_Dog_Act_Env) |12,480train/500validation rows; audio_id/environement/activity; MIT card | Deferred activity/environment-from-audio classification; not visible-dog source labels |
| [DogSpeak](https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset) | Card77,202bark sequences/156dogs/5breeds; WAV+dogID/breed/sex metadata; CC BY-NC-SA4.0 | Future canine representation/identity learning; no matching videos/visual source labels verified |
| [Barkopedia Individual Dog Recognition](https://huggingface.co/datasets/ArlingtonCL2/Barkopedia_Individual_Dog_Recognition_Dataset) |7,137training labels and709exposed validation labels,60dog IDs; MIT card | Appropriate future audio identity classifier/evaluation; not a visible multi-dog vocalizer benchmark |

The last dataset card describes8,924clips including1,787test clips(709public,
1,078private). The actual validation_labels.csv has709rows; do not describe all
test-related labels as unavailable. Actual CSV headers are audio_id,pred_dog_id;
the card says these are manually generated/verified dataset labels despite the
`pred_` column prefix. Metadata ID overlap was checked; audio-content/source/session
independence was not. Exact hashes/counts in barkopedia-individual-review.json.
DogSpeak card values were inspected, not independently counted from all audio.

The activity dataset's environment column is literally spelled `environement`;
preserve it in an adapter before any explicit renamed output. Its audio IDs restart
across train/validation, so scope by split. No bark onset/offset, video mapping,
dog-box or per-event visible-vocalizer columns were found. Exact review in
barkopedia-act-env-review.json. A license declared for one task does not transfer
to another Barkopedia dataset; in particular, Vocal Detection is a separate card.

These are useful resources for the audio branch. The already executed mouth/audio
pilot does not require downloading them merely to continue development. To measure
which visible dog barked, matching video plus source/bark timing annotations are
still needed. An existing CVAT export is enough to verify import compatibility;
independent reviewed recordings are needed for held-out accuracy claims.

No non-bark continuous negatives are implied by collections of positive bark
clips. Audio dog-ID labels do not map automatically to visual tracker IDs, and
neither breed labels nor acoustic matches should become trusted enrollment labels.
DogSpeak directory dog_7a/dog_7b is one underlying dog split for file-count limits,
not two independent identities. Dataset licenses, source-media rights and any
future model redistribution remain separate records.
