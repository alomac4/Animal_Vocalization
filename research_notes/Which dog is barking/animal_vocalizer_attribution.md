# Animal vocalizer attribution, individual vocal identity, and visual vocalization cues

Researched 2026-11-23. Scope is animal-specific work: rodents, birds, primates, livestock and dogs. Project context: phone video of 2 to 30 dogs, one microphone, YOLO boxes, a tracker and a bark-pulse detector. The current best cue is pulse-locked upper-box motion, at 60 to 65% precision on composites against about 42% chance.

## (a) How do groups attribute a call to the animal that produced it when several are present?

### Takeaway
Almost all solid lab attribution relies on multi-channel hardware: microphone arrays or acoustic cameras for rodents, marmosets and pigs, and animal-borne accelerometers or backpack microphones for songbirds. Accuracy above 90% comes only from on-body sensors, or from dense arrays in small enclosures. The 2026 V33DA benchmark in zebra finches found that video-only cues (3D pose motion, active-speaker-style RGB crops) are only modestly above chance on familiar birds and fall to chance or worse on unseen birds. That is the closest published analogue to this project's single-mic plus video setting.

### Cited Findings
**Rodents (USVs, microphone arrays plus video tracking)**
- Neunuebel et al. 2015 (eLife, mice) used a 4-channel microphone array to localize USVs from socially interacting adult mice. They showed that females also vocalize during courtship, overturning the assumption that males produce nearly all USVs. — [eLife 2015](https://elifesciences.org/articles/06203)
- Warren et al. (mice) doubled the array to 8 channels to raise SNR. Their pipeline has three stages: detection, then localization (estimating where in the arena the sound originated), then assignment (attributing it to a tracked animal). — [PMC8256447](https://pmc.ncbi.nlm.nih.gov/articles/PMC8256447)
- A later high-precision localization paper reports a median localization error of 38.7 mm for the earlier 4-mic approach. That is too large for close facial interactions and "leaves room for erroneous assignments". — [Sci Rep 2017, PMC5462771](https://pmc.ncbi.nlm.nih.gov/articles/PMC5462771); [Nature PDF](https://www.nature.com/articles/s41598-017-02954-z.pdf)
- USVCAM (mice) is a compact microphone-array "acoustic camera" combined with a video camera, built for simpler and faster USV localization and assignment, including in home cages. — [PMC9379670](https://pmc.ncbi.nlm.nih.gov/articles/PMC9379670)
- HyVL (mice) is a hybrid system pairing a high-resolution acoustic camera with ultrasonic microphones. Its authors note that assignment is hardest at close contact, which is where most USVs are emitted. — [bioRxiv 2023](https://www.biorxiv.org/content/10.1101/2023.01.18.524540v1.full.pdf)
- VCL benchmark (Peterson et al., NeurIPS 2024 Datasets and Benchmarks; gerbils and mice) has 767,295 sounds with ground-truth sources across 9 conditions, recorded with synchronized video. Task 1 is sound-source localization (classical vs DNN). Task 2 is assigning vocalizations to individuals in a dyad. Networks trained on low-frequency sounds failed on high-frequency ones and did not generalize across call types. Subsets include SoloGerbil, DyadGerbil, GerbilEarbud, SoloMouse, DyadMouse and MouseEarbud. — [NeurIPS poster](https://neurips.cc/virtual/2024/poster/97470); [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.20.613758.full.pdf); [dataset portal](https://vclbenchmark.flatironinstitute.org/)
- An eLife article on rodent caller attribution states that existing methods for determining which animal emitted a sound have high error rates. I could not retrieve its method or its numbers. — [eLife 86126](https://elifesciences.org/articles/86126.pdf)

**Songbirds (wearables, with video and arrays as alternatives)**
- Anisimov et al. 2014 (Nature Methods, zebra finches) used back-mounted sound and acceleration recorders. Accelerometers separated individual vocalizations regardless of background noise or how many birds were calling, and were the only practical option in noisy, unconstrained conditions. — [Nat Methods 2014](https://link.springer.com/10.1038/nmeth.3114); [PDF](https://www.vyssotski.ch/Publications/NMeth2014.pdf)
- BirdPark (Rüttimann, Hahnloser et al.) records up to 8 songbirds, each wearing an accelerometer transmitter whose signal is sent over FM radio, alongside microphones and multiple cameras. Device clocks drift, so recordings must be aligned after the fact. The public data holds groups of 2, 4 or 8 birds, 112 minutes across 4 experiments. — [bioRxiv 2022](https://www.biorxiv.org/content/10.1101/2022.09.23.509166v1.full.pdf); [Zenodo](https://zenodo.org/records/13144875)
- **V33DA, "Who Called?"** (Basha, Zai, Salzmann, Hahnloser et al., arXiv October 2026, zebra finch groups of 3 to 4) is a benchmark of 33,625 verified events from 10 individuals. It provides 5-channel audio, 3 camera views, calibrated 3D pose per candidate, radio telemetry, and an on-body vibration channel that serves as ground truth and is withheld from the models. — [arXiv 2610.38109](https://arxiv.org/abs/2610.38109)
  - Caller-attribution accuracy (%), reported as session-disjoint / held-out experiments BP01, BP02, BP05 / leave-one-individual-out (LOO) mean:
    - Random: 28.3 / 24.8 / 33.3 / 24.6 / 27.0.
    - **PoseMotion**, a pose-only control scoring "short-window beak/head/backpack motion": 42.5 / 35.8 / 43.4 / 28.8 / **17.0**, below random on LOO.
    - **VideoCandidate**, an RGB active-speaker-style control adapted from AVA, TalkNet and UniTalk methods: 44.6 / 25.0 / 37.2 / 33.3 / 26.9.
    - SRP physics beamforming (no training): 51.0 / 52.4 / 62.2 / 35.8 / 53.5.
    - SELDnet++ (slot): 86.5 / 39.8 / 44.0 / 36.9 / 0.0. It memorizes familiar callers and collapses on unseen ones.
    - SpatialScorer: 73.0 / 56.7 / 69.1 / 55.0 / 49.5.
    - BeamFusion: 66.6 / 44.9 / 54.5 / 34.1 / 27.6.
    - Whisper-candidate: LOO 12.1.
    - Frozen audio front ends: 74 to 75 session-disjoint but only 22.8 to 24.1 LOO.
    - On-body reference ceiling: 99.2 / 91.9 / 98.0 / 96.6 / 91.3.
  - The authors' conclusion is that methods exploiting familiar vocal identity do well on known callers but "degrade sharply on unseen ones". Candidate-aware methods with explicit spatial reasoning transfer better. — [arXiv HTML](https://arxiv.org/html/2610.38109)

**Primates**
- Cabrera-Moreno, Mircheva and Burkart (bioRxiv, January 2026, common marmosets) used a commercial acoustic camera. Static localization was accurate to 1 to 3 cm. In natural family recordings (519 calls), 96.5% of calls were detected and 97.6% of detected calls were correctly assigned (94.2% overall). With two playback emitters, assignment was about 98%; it was worse with four crowded emitters. — [bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.01.18.699877v1)
- A marmoset home-cage dataset combines stereo-video pose keypoints with audio. Behavioural state correlated with the vocalization rate of other colony members, but the dataset does not attribute calls from pose. — [eLife reviewed preprint 103586](https://elifesciences.org/reviewed-preprints/103586)

**Livestock**
- A 64-microphone acoustic camera mapped sound intensity onto video as a heat map for newly weaned piglets. Screams and squeals were localized best at 20 cm or more, and the system was not yet ready for farms (poor localization of grunts). — [Utrecht thesis](https://studenttheses.uu.nl/handle/20.500.12932/48994)
- Sound cameras were used alongside a security camera at farrowing and detected sounds more accurately than humans. — [PMC10668711](https://pmc.ncbi.nlm.nih.gov/articles/PMC10668711)
- In a tail-biting study (Sci Rep 2024), individual biters could be identified by detecting pig screams in audio recordings, and screams preceded hanging tails. The pigs carried ear tags, so the identity link came from observation and tags, not from the voice. — [PMC10894255](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10894255/)
- An audio-visual coughing-pig system pairs audio cough detection with video pig detection to localize the cough to a pen or individual pig. — [PMC11598093](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11598093/)
- A wildlife acoustic-localization review lists individual identification among the purposes of localization arrays and notes a lack of automated methods. — [PMC7381569](https://pmc.ncbi.nlm.nih.gov/articles/PMC7381569)

**Dogs and audio-visual data**
- DogSpeak (ACM Multimedia 2025) contains 77,202 bark sequences from 156 dogs of 5 breeds (33.16 hours), built from social-media videos. — [DogSpeak PDF](https://kenzhu2000.github.io/papers/acmmm25-dogspeak.pdf) (search-result summary; the PDF text could not be parsed)
- A Shiba Inu lexical dataset from YouTube has 10,779 quadruplets from 3,068 videos, pairing vocalizations with location and activity context. — [arXiv 2309.13086](https://arxiv.org/html/2309.13086v1)
- AudioSet's "Bark" class has 2,632 videos (7.3 hours) with clip-level labels only. — [AudioSet Bark](https://research.google.com/audioset/dataset/bark.html)

### Inferences
- I found no published system that attributes barks to individual dogs in multi-dog video from a single microphone. Every high-accuracy attribution system above relies on spatial audio (arrays or acoustic cameras) or on-body sensors. Neither is available in consumer phone video.
- V33DA is the most relevant evidence for this project. Pose-motion and active-speaker video cues gave about 42 to 45% on familiar birds against 28% random, but fell to chance or below on held-out individuals. The project's pulse-locked upper-box motion (60 to 65% against about 42% chance on synthetic composites) is a comparable or better margin. Real-video performance on unseen dogs may still drop, as it did in V33DA.
- V33DA also suggests that audio "vocal identity" methods overfit to known individuals. That matches the project's weak voice-signature result (pair AUC 0.74) and argues against relying on per-dog voice templates for strangers' dogs.
- Dogs are larger, barks are louder and more broadband, and bark onsets are more impulsive than finch calls. Whole-body recoil, head thrust and jaw opening may therefore be more visible than finch beak and head motion. This is an untested hypothesis.

### Gaps
- I could not find a paper or tool literally named "Mouse Ultrasonic Source Estimator" (MUSE). The search surfaced only the related array papers above. Exact MUSE localization numbers and the VCL Task 2 dyad accuracy were not retrieved; PMC was blocked by a bot check.
- VocalMat and DeepSqueak are USV detection and classification tools. I did not verify whether either includes caller assignment.
- I did not search bat attribution work.
- I found no poultry or cattle work that attributes calls to individuals in groups.
- DogSpeak's per-video dog-identity construction (whether each clip has a single dog) is unverified.

## (b) Individual identity from vocalizations, especially dog barks

### Takeaway
Dog barks carry individual signatures, but reported closed-set accuracy is modest: about 50 to 80% across 8 to 74 dogs. Results come from single-breed or same-recording-session datasets and are context-sensitive. General bioacoustic embeddings have been probed on individual ID (BEANS-Dogs, a 10-class task; zebra finch), but no strong open-set, cross-session dog result exists. This is consistent with the project's AUC of 0.74.

### Cited Findings
- **Yin and McCowan 2004** (Animal Behaviour 68:343–355): 10 adult dogs of 6 breeds in 3 contexts. Discriminant analysis split barks into context subtypes even within individuals, and individual dogs could be identified from bark spectrograms. — [PDF](https://cattledogpublishing.com/wp-content/uploads/2022/01/YinMcCowan04.pdf)
- **Molnár et al. 2008** (Animal Cognition, 10.1007/s10071-007-0129-9): more than 6,000 barks from 14 Mudi dogs in 6 situations, classified with genetic-programming-based machine learning. Context accuracy was 43% and individual accuracy 52%, both reported as well above chance. Human listeners only modestly discriminated individual dogs. — [Springer](https://link.springer.com/doi/10.1007/s10071-007-0129-9); [ScienceDaily](https://sciencedaily.com/releases/2008/01/080116095531.htm)
- **Larrañaga, Bielza, Pongrácz et al. 2015** (Animal Cognition 18:405–421): 8 Mudi dogs in 7 situations, 800 barks with 29 acoustic features each, comparing supervised classifiers (including naive Bayes) with variable selection. Press coverage reports 80.25% correct classification; the snippet is truncated, so the task and model behind that figure are unverified. — [Springer](https://link.springer.com/article/10.1007/s10071-014-0811-7); [author PDF](https://cig.fi.upm.es/wp-content/uploads/2024/01/Comparing-supervised-learning-methods-for-classifying-sex-age-context-and-individual-Mudi-dogs-from-barking.pdf); [ScienceDaily 2015](https://www.sciencedaily.com/releases/2015/05/150528083631.htm)
- **Molnár et al. 2009** (dog perception, playback): dogs discriminate both between contexts and between individuals barking in the same context. — [PubMed 19596426](https://pubmed.ncbi.nlm.nih.gov/19596426/)
- **Abzaliev, Pérez-Espinosa and Mihalcea 2024** (arXiv 2404.18739, LREC-COLING 2024): 74 dogs recorded in Mexico. Individual dog recognition reached 49.95% with Wav2Vec2 pretrained on human speech and fine-tuned, 23.74% trained from scratch, against a 5.03% majority baseline. Breed accuracy was 62%. The data are not public. — [arXiv](https://arxiv.org/html/2404.18739v1)
- **BEANS-Dogs** is a 10-class dog-bark individual-ID task in the BEANS benchmark, scored by top-1 accuracy and used to evaluate general audio models such as AudioFM (2026). Exact scores were not retrieved. — [AudioFM arXiv 2610.34183](https://arxiv.org/pdf/2610.34183)
- **NatureLM-audio** (2024) extends BEANS to BEANS-Zero, adding call type, life stage, captioning and individual counting. — [arXiv 2411.07186](https://arxiv.org/pdf/2411.07186)
- **"What Matters for Bioacoustic Encoding"** (2025) includes individual identification among its evaluation tasks and finds that mixing general audio into bioacoustic training helps transfer. — [arXiv 2508.11845](https://arxiv.org/html/2508.11845v1)
- **BirdAVES in the wild** (NeurIPS 2025 workshop, zebra finch): 2,915 outdoor clips from 173 individuals gave test macro-F1 of 0.726 and top-5 retrieval of 0.868. — [NeurIPS 2025](https://neurips.cc/virtual/2025/131511)
- **VocSim** (2025) includes a mouse USV individual-identity task in a training-free, zero-shot embedding benchmark. — [arXiv 2512.10120](https://arxiv.org/pdf/2512.10120)
- In V33DA, frozen audio front ends scored 74 to 75% session-disjoint but about 23 to 24% on leave-one-individual-out caller attribution. Learned identity-like cues do not transfer to unseen individuals. — [arXiv 2610.38109](https://arxiv.org/html/2610.38109)

### Inferences
- The best evidence suggests bark-based voice ID is a weak, closed-set cue. Within a single video, a few labelled or confidently attributed barks per dog might allow clustering. Cross-video or open-set identity is not supported.
- A wav2vec2 or bioacoustic-encoder fine-tuned on a speaker-verification-style objective (pairs and triplets across sessions) is the literature-consistent upgrade over a breed-classifier embedding. Expected gains are uncertain, because the published closed-set numbers on 74 dogs are only about 50%.

### Gaps
- No found dog study reports a cross-context or cross-session individual-ID split with modern deep learning.
- Exact Yin and McCowan classification percentages were not retrieved.
- BEANS-Dogs scores for BEATs, AVES, Perch, BirdNET, AudioMAE and animal2vec were not retrieved. I found no evidence specific to individual-level dog discrimination for BioLingual or animal2vec.

## (c) Visual body cues of vocalization and animal pose tools

### Takeaway
Pose-based "is it vocalizing" detection works in close-up primate face video. In lemurs and small apes, facial-gesture classifiers exceed 90% in some setups. In group-level attribution, however, pose-motion controls barely beat chance (V33DA). General quadruped pose models (SuperAnimal-Quadruped, AwA-Pose, AP-10K) include mouth or nose points, but dense jaw keypoints for dogs are limited.

### Cited Findings
- A 2024 Ecological Informatics paper (University of Turin group) classified whether lemurs and small apes were vocalizing from facial gestures, using deep-learning pose estimation on video. Some classification rates exceeded 90%. The full text was not parsed, so species details and features are unverified. — [IRIS UniTo PDF](https://iris.unito.it/retrieve/04f3df73-fe30-4af6-ac7e-5fffbdecf2dd/1-s2.0-S1574954124003893-main-3.pdf)
- V33DA's PoseMotion uses short-window beak, head and backpack 3D keypoint motion, and gave 42.5% session-disjoint against 28.3% random, and 17.0% LOO. VideoCandidate, the RGB active-speaker control, gave 44.6% and 26.9%. — [arXiv 2610.38109](https://arxiv.org/html/2610.38109)
- SuperAnimal (Ye, Mathis et al., Nature Communications 2024, 15:5165) provides pretrained models including SuperAnimal-Quadruped, trained on Quadruped-80K. That set merges AwA-Pose, AnimalPose, AcinoSet and others, is rich in dogs, cats, horses and cattle, and maps all keypoint names to a unified vocabulary (with annotator bias). — [PMC11192880](https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880); [Zenodo](https://zenodo.org/records/10619173)
- AwA-Pose (Banik, Li and Dong 2021) has 39 quadruped keypoints, including "Mouth End Left" and "Mouth End Right" (mouth corners). — [arXiv 2108.13958](https://arxiv.org/pdf/2108.13958)
- In human audio-visual speech methods (AV-HuBERT and related work), mouth-ROI crops aligned at video frame rate are paired with filterbank or MFCC features. This is the template for active-speaker detection that V33DA adapted (TalkNet-style). — [arXiv 2201.02184](https://arxiv.org/pdf/2201.02184)

### Inferences
- For phone video of distant dogs, mouth corners from quadruped models at low resolution are likely noisy. That is consistent with the project's weak DogFLW lip-separation and mouth-pixel results. Coarser cues are better supported: head-keypoint displacement, and neck or withers recoil locked to bark onsets. They are cheap to test with SuperAnimal-Quadruped head, nose and withers points against the current upper-box motion baseline.
- V33DA shows that a learned RGB active-speaker model needs many in-domain examples and still generalized poorly. A handcrafted onset-locked motion score with per-video normalization may be more robust than a trained visual model, given the data available.

### Gaps
- No found work uses pose or keypoint motion to time or attribute dog barks.
- No found study measures thorax or abdomen movement during vocalization in dogs or other quadrupeds from video.
- StanfordExtra (dog keypoints), ViTPose-animal, APT-36K and Animal Kingdom keypoint definitions were not checked within the tool budget. Whether SuperAnimal-Quadruped outputs a separate jaw or chin point is unverified.
