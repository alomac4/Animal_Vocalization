# Active Speaker Detection (ASD) and Audio-Visual Synchrony: transfer to "which dog is barking"

Scope: state-of-the-art human ASD and AV-sync methods, what visual input they need, accuracy, compute, code and licences, and evidence on body-based, non-face and animal settings. Project context: one phone microphone, 2–30 YOLO-tracked dogs, bark-interval detector plus 10 ms bark-pulse peaks; best current cue is pulse-locked upper-box motion (60–65% precision at 25–31% coverage on synthetic composites, chance about 42%).

Research date: 2026-11-23. About 17 tool calls. Some figures come from search-engine snippets of primary pages rather than a full read of the paper; these are marked "(snippet)".

## Q1. How do the main ASD / AV-sync methods work, and what accuracy and compute do they report?

### Takeaway
On AVA-ActiveSpeaker, human ASD has levelled off at about 94–96% mAP. Every leading model takes a sequence of face crops for each candidate plus a shared audio track (usually 13-dim MFCC). They differ mainly in how much temporal and inter-candidate context they model. Light-ASD (MIT licence, about 1M params) and LoCoNet are the most practical open baselines. Synchformer is the main general-sound (non-lip) AV-sync model with MIT weights.

### Cited Findings
**Benchmark comparison table (AVA-ActiveSpeaker validation, from the Light-ASD paper, CVPR 2023):** TalkNet 15.7M params / ~1.5 GFLOPs / 92.3 mAP; ASDNet 51.3M / 14.9G / 93.5; EASEE-50 >74.7M / >65.5G / 94.1; SPELL 22.5M / 2.6G / 94.2; MAAS 22.5M / 2.8G / 88.8; UniCon >22.4M / >1.8G / 92.2; Light-ASD 1.0M / 0.6G / 94.1. — [Light-ASD paper (arXiv 2303.04439)](https://arxiv.org/html/2303.04439)

**Light-ASD (Liao et al., CVPR 2023)**
- Input: one candidate's face sequence resized to 112×112, plus 13-dim MFCC audio. The visual encoder splits 3D convolutions into 2D spatial and 1D temporal convolutions. Audio and visual features are summed, then passed through a BiGRU and an FC layer. Each candidate is scored independently, with no inter-speaker context. — [Light-ASD paper](https://arxiv.org/html/2303.04439)
- Speed on an RTX 3090: 4.49 ms for 1 frame, 96 ms for 1,000 frames. By comparison, EASEE-50's AV encoder took 2,069 ms for 1,000 frames. — [Light-ASD paper](https://arxiv.org/html/2303.04439)
- Columbia (no fine-tuning): 81.1 average F1, versus 56.2 for TalkNet and 68.1 for LoCoNet. Accuracy falls as the number of faces per frame rises. For small faces (<64 px wide) the paper claims +3.2% mAP over prior methods. — [Light-ASD paper](https://arxiv.org/html/2303.04439)
- Code is MIT-licensed and includes AVA weights and a TalkSet fine-tuned weight. A demo script runs on raw videos and draws green/red boxes. — [Light-ASD GitHub](https://github.com/Junhua-Liao/Light-ASD)

**LoCoNet (Wang et al., CVPR 2024; arXiv 2023)**
- Long-term intra-speaker modelling (LIM) uses self-attention over one candidate's frames plus AV cross-attention. Short-term inter-speaker modelling (SIM) uses convolution across S candidates with a 7-frame receptive field. Defaults are S=3 (target + 2 context speakers) and T=200 frames (~8 s). — [LoCoNet arXiv v2](https://arxiv.org/html/2301.08237v2)
- Reported results: 95.2 mAP on AVA, 97.2 on Talkies, 68.4 on Ego4D (TalkNet 51.7; challenge winner 60.7). Compute is 34.3M params and 0.51 GFLOPs per face crop on average. — [LoCoNet arXiv v2](https://arxiv.org/html/2301.08237v2)
- The arXiv abstract gives inconsistent numbers (Ego4D 59.7, Columbia 68.1), while the CVPR version and body text say Ego4D 68.4. — [LoCoNet arXiv abstract](https://arxiv.org/abs/2301.08237v2) vs [CVPR 2024 page](https://openaccess.thecvf.com//content/CVPR2024/html/Wang_LoCoNet_Long-Short_Context_Network_for_Active_Speaker_Detection_CVPR_2024_paper) (snippet)
- Code: [github.com/SJTUwxz/LoCoNet_ASD](https://github.com/SJTUwxz/LoCoNet_ASD). I did not check the licence. — [LoCoNet arXiv v2](https://arxiv.org/html/2301.08237v2)

**TalkNet (Tao et al., ACM MM 2021)**
- TalkNet uses audio and visual temporal encoders, then cross-attention and self-attention over long temporal context. It is the reference baseline most later work compares against. — [TalkNet arXiv 2107.06592](https://www.arxiv.org/pdf/2107.06592) (snippet-level; architecture not re-read in full)
- The repo's pretrained model scores 92.3 mAP on AVA validation and 90.8 on test. The author reports 92.1–92.6 across reruns. The repo also covers TalkSet training and Columbia evaluation. — [TalkNet GitHub](https://github.com/TaoRuijie/TalkNet_ASD); [FAQ](https://github.com/RedHenLab/TalkNet-ASD/blob/main/FAQ.md)
- Licence: a third-party index lists it as MIT, but I could not confirm this from the official repo. — [ecosyste.ms index](https://awesome.ecosyste.ms/projects/github.com%2FTaoRuijie%2FTalkNet-ASD)

**SPELL / STHG / GraVi-T (Min et al., ECCV 2022; Intel Labs)**
- SPELL turns ASD into node classification on a spatio-temporal graph. Each face-crop feature is a node, and edges link the same person over time and co-occurring people. Graphs span about 90 s of context. SPELL runs on precomputed features (RESNET18/50-TSM-AUG). — [SPELL arXiv](https://arxiv.org/abs/2207.07783v2); [GraVi-T GitHub](https://github.com/IntelLabs/GraVi-T)
- AVA validation mAP: 88.0 → 94.2 with the graph on ResNet18-TSM features, and 89.3 → 94.9 on ResNet50-TSM features. — [GraVi-T GitHub](https://github.com/IntelLabs/GraVi-T)
- Ego4D validation: SPELL 71.3 mAP and STHG 75.7 mAP, versus TalkNet 50.6 mAP@0.5. SPELL and STHG won the Ego4D AVD challenges in 2022 and 2023. — [GraVi-T GitHub](https://github.com/IntelLabs/GraVi-T); [SPELL repo](https://github.com/kylemin/SPELL)
- GraVi-T is Apache-2.0 with a "Non-Commercial research quality" disclaimer. The repo is archived and unmaintained. — [GraVi-T GitHub](https://github.com/IntelLabs/GraVi-T)

**ASDNet and EASEE**
- ASDNet scores 93.5 mAP at 51.3M params. EASEE-50 (end-to-end, Alcázar et al. 2022) scores 94.1 at >74.7M params / >65.5 GFLOPs, roughly 100× Light-ASD's compute for the same mAP. — [Light-ASD paper](https://arxiv.org/html/2303.04439); [EASEE arXiv 2203.14250](https://arxiv.org/pdf/2203.14250)

**Newest AVA claims (2024–2026, preprints, self-reported)**
- D²Stream (arXiv Dec 2025) reports 95.6 AVA mAP and claims about 80% lower compute than the GNN SOTA "AFs-Net". MuSED (2024) also reports 95.6, using target-speaker-extraction pretraining. — [D²Stream](https://arxiv.org/html/2512.19130v1); search summary of MuSED (snippet)
- GateFusion (WACV 2026) reports 77.8 Ego4D-ASD, 86.1 UniTalk and 96.1 WASD, with only "competitive" AVA results. — [arXiv 2512.15707](https://arxiv.org/abs/2512.15707v1) (snippet)

**AV synchrony models**
- SyncNet ("Out of Time", Chung & Zisserman, ACCV-W 2016) is a two-stream ConvNet that maps mouth crops and audio into a joint embedding, trained on unlabelled video. Negatives are made by randomly shifting audio against video. The authors also applied it to ASD on Columbia. — [Oxford ORA](https://ora.ox.ac.uk/objects/uuid:6bdd4768-6fbd-40ac-8efc-edca8a0325b3); [survey describing negatives](https://arxiv.org/pdf/2005.03201)
- VocaLiST (Interspeech 2022) is a transformer lip–voice sync model aimed at singing, where sustained vowels make sync harder. Its evaluation code comes from SyncNet. — [VocaLiST arXiv](https://arxiv.org/abs/2204.02090v2); [GitHub](https://github.com/vskadandale/vocalist)
- Synchformer (Iashin, Xie, Rahtu, Zisserman, ICASSP 2024)
  - Method: segment-level (0.64 s) features from contrastive AV pretraining, then a transformer that classifies the offset into 21 classes (±2 s, 0.2 s steps inferred). It targets "sparse" in-the-wild sounds, not just speech.
  - Repo accuracy: LRS3 86.6 / 99.6 (Acc@1 / ±1 class); VGGSound-Sparse 43.8 / 60.2 (VGGSound model) and 47.2 / 67.4 (AudioSet model).
  - A "synchronizability" head reaches 0.83 AUROC.
  - MIT licence, inputs are 25 fps, 256 px and 16 kHz.
  - The ICASSP poster quotes higher VGGSound-Sparse numbers (52.9 / 70.1), which conflict with the repo.
  - Sources: [Synchformer GitHub](https://github.com/v-iashin/Synchformer); [arXiv 2401.16423](https://arxiv.org/abs/2401.16423)

### Inferences
- For dogs, the useful part of these models is the recipe: a per-candidate visual temporal encoder, a shared audio encoder, fusion, and context across time and candidates. The pretrained weights are not useful, because every AVA-style model is trained on 112×112 human face crops.
- Light-ASD's cost of about 0.2 GFLOPs per candidate per clip means even 30 dog tracks are cheap. Compute is not the obstacle; training data is.
- Synchformer's 0.2 s offset resolution is far coarser than the project's 10 ms pulse peaks. General AV-sync models are designed to find a clip-level offset, not to decide which of several co-located objects is emitting sound.

### Gaps
- I did not fetch the TalkNet, ASDNet or EASEE papers in full, so their architecture descriptions are brief and partly snippet-based. I did not confirm licences for LoCoNet, TalkNet or EASEE.
- I found no independently maintained AVA leaderboard; the 2025 claims of 95.6 are self-reported preprints.

## Q2. Which methods use body or whole-person crops, and how well do they work?

### Takeaway
Body cues help mainly when faces are hard to see, but no strong body-only ASD exists. The best body-based model (BIAS) loses most of its accuracy on AVA when the face is masked out: 44.8 mAP with the face hidden versus 92.4 for the full face + body + audio model. Egocentric benchmarks (Ego4D) show that face-dependent ASD collapses to 50–75% mAP when faces are small, moving or missed.

### Cited Findings
- **BIAS (Roxo et al., arXiv Dec 2024)**
  - Architecture: face, body and audio streams. Body crops are resized to 112×112 and encoded with 3D conv + ResNet18 + SE plus temporal Conv1D. Audio is MFCC into SE-ResNet34, fused with 8-head self-attention. For AVA, body boxes come from AVA-Actions.
  - Results: AVA 92.4 mAP (Light-ASD 94.1). On WASD "hard" categories (FO / HVN / SS) BIAS scores 95.9 / 85.6 / 82.5, versus 95.4 / 84.7 / 77.9 for Light-ASD and 93.1 / 81.4 / 77.5 for TalkNet. Columbia F1 is 86.8 (Light-ASD 81.1, LoCoNet 68.1, TalkNet 56.2).
  - Code: [github.com/Tiago-Roxo/BIAS](https://github.com/Tiago-Roxo/BIAS).
  - Source: [BIAS arXiv 2412.05150](https://arxiv.org/html/2412.05150v1)
- **BIAS body-only ablation:** with the face region masked out of the body crop, AVA mAP is 44.8 and WASD 76.0. With the face visible inside the body crop, the scores are 62.7 and 84.6. — [BIAS arXiv](https://arxiv.org/html/2412.05150v1)
- **ASDnB (Roxo et al., Dec 2024):** merges face and body features at several stages of feature extraction, motivated by surveillance-type settings where faces are poorly visible. — [ASDnB arXiv 2412.08594](https://arxiv.org/html/2412.08594v1) (snippet)
- **FabuLight-ASD (Carneiro & Wermter, Nov 2024):** adds skeleton pose to Light-ASD's face crop and still requires faces. Evaluated on WASD, which has reliable pose annotations. — [arXiv 2411.13674](https://arxiv.org/html/2411.13674v2) (snippet)
- **Afouras et al. "Self-Supervised Learning of Audio-Visual Objects from Video" (ECCV 2020)**
  - Works without a face or object detector: AV attention maps localise sound sources and optical flow tracks them.
  - Competitive with face-detector-based ASD and significantly better than other self-supervised methods.
  - Generalises to cartoons and puppets.
  - Source: [arXiv 2008.04237](https://arxiv.org/abs/2008.04237)
- **Ego4D egocentric ASD**
  - Results: TalkNet ~50.6–51.7, LoCoNet 68.4, SPELL 71.3, STHG 75.7, GateFusion 77.8 mAP.
  - Detector bottleneck: STHG's report says assuming a perfect face detector lifts ASD mAP from 71.3 to 75.7, so missed faces are a real limit.
  - For diarization, an off-the-shelf VAD that removes camera-wearer speech improved DER by >4%.
  - Sources: [GraVi-T](https://github.com/IntelLabs/GraVi-T); [LoCoNet](https://arxiv.org/html/2301.08237v2); [STHG arXiv 2306.10608](https://arxiv.org/pdf/2306.10608) (snippet); [Intel Ego4D 2022 report](https://arxiv.org/pdf/2210.07764) (snippet)
- **Small-face results on AVA:** LoCoNet scores 77.8 mAP on small faces versus 97.3 on large faces. By number of visible faces it scores 97.0 (1 face), 94.6 (2) and 87.4 (3). — [LoCoNet arXiv v2](https://arxiv.org/html/2301.08237v2)

### Inferences
- The human evidence matches the project's own finding: the face/mouth region carries most of the signal, and whole-body crops add robustness without replacing it. For dogs, where faces (DogFLW) are often unusable, body/box motion is the only consistently available cue, so a ceiling well below human-face ASD should be expected.
- Human ASD accuracy drops sharply from 1 to 3 candidates and with small targets (97 → 87 mAP; 97 → 78 mAP). With 2–30 small dog boxes the setting is harder than any human benchmark.
- BIAS's body-only 44.8 AVA mAP (masked face) roughly matches the regime the project already sits in: a body cue that beats chance but is weak.
- The Afouras-style detector-free AV attention approach is the closest published precedent for non-face sources, but it was shown on speech-like sources (puppets, cartoons), not animals.

### Gaps
- I found no strictly body-only ASD paper with competitive numbers. I did not read ASDnB or FabuLight-ASD numbers in full.
- I did not obtain per-condition (small vs large target) numbers for body-based models.

## Q3. Has anyone adapted ASD or AV-sync models to animals or other non-face sources?

### Takeaway
I found no published work that applies a human ASD model (TalkNet, LoCoNet, Light-ASD) to animals. The closest work is (a) caller attribution in lab animals, which relies on microphone arrays, 3D pose or on-body sensors rather than a single mic, and (b) instance-level sound-source localisation in general video. Some of that work explicitly includes the "find the barking dog among several dogs" case, and it shows current models struggle with same-category instances.

### Cited Findings
- **V33DA (Basha et al., arXiv Oct 2026, NeurIPS 2026 Datasets & Benchmarks)**
  - Data: zebra-finch groups recorded with 5-channel audio, 3 camera views, calibrated 3D pose per candidate and radio telemetry. 33,625 events are verified with on-body accelerometers, from 10 birds across 3 experiments.
  - Task: pick the caller among the visible candidates.
  - Finding: methods that exploit familiar vocal identity do well on known birds but degrade sharply on unseen individuals. "Candidate-aware" methods with explicit spatial reasoning transfer substantially better.
  - Code is on GitHub and the data on Hugging Face; the paper is CC BY 4.0.
  - Sources: [arXiv abs](https://arxiv.org/abs/2610.38109); [code](https://github.com/marisbasha/v33da); [data](https://huggingface.co/datasets/songbirdini/v33da)
- **Rodent Vocal Call Locator (VCL) benchmark (NeurIPS 2023 D&B):** synchronised video and multi-channel audio for localising rodent vocalisations. It notes that precise caller identity otherwise needs invasive on-body sensors. — [PMC11430026](https://pmc.ncbi.nlm.nih.gov/articles/PMC11430026); [NeurIPS page](https://nips.cc/virtual/2023/79722)
- **Arabian babblers:** a 64-microphone array plus camera overlaid call locations on video, and the birds were ringed so each localised call could be tied to an individual. — [Frontiers in Bird Science 2024](https://www.frontiersin.org/journals/bird-science/articles/10.3389/fbirs.2024.1385017/pdf) (snippet)
- **CI-AVL (Cross-Instance AV Localization, AAAI 2026)**
  - Localises a target sound using a visual prompt from a different instance of the same class; the paper's motivating example is finding the barking dog from an image of another dog.
  - Positions itself as a benchmark for "identity-aware localization".
  - The full text was blocked by bot protection, so I have no numbers.
  - Source: [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/39175/43136) (snippet)
- **AVATAR (Choi et al., ICCV 2025)**
  - A video-centric AV localisation benchmark with "Multi-entity" (9,322 instances: the sounding one among visually similar objects) and "Mixed-sound" (3,822: multiple same-category instances) scenarios, out of 28,516 total instances.
  - The full PDF was too large to fetch, so I have no per-scenario numbers.
  - Sources: [arXiv 2507.04667](https://arxiv.org/pdf/2507.04667); [supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Choi_Whats_Making_That_ICCV_2025_supplemental.pdf)
- **Other same-category localisation work:** a 2026 preprint on "Whence the Voice?" dual-source self-supervised AV localisation, a VGGSound-Duet mask benchmark covering spatially separated same-category sources, and "Seeing Sound, Hearing Sight" on modality bias in sound localisation. — [arXiv 2608.05816](https://arxiv.org/pdf/2608.05816); [arXiv 2505.11217](https://arxiv.org/html/2505.11217v1) (snippets only)
- **Afouras et al. 2020:** the AV-object model generalises to non-human puppets and cartoons. — [arXiv 2008.04237](https://arxiv.org/abs/2008.04237)

### Inferences
- The animal-attribution literature mostly solves "who called" with spatial audio (mic arrays) plus pose, or with body-worn sensors as ground truth. With one phone microphone, the project cannot use spatial reasoning, so it depends entirely on visual–temporal synchrony. That is the hardest variant.
- V33DA's result that identity-based methods do not transfer to unseen individuals argues against relying on per-dog voice identity, and supports per-candidate visual–audio synchrony scoring, which the project already prefers.
- V33DA and VCL are the closest sources of verified-caller methodology, and could also serve as pretraining or ablation data, although birds and rodents look very different from dogs.

### Gaps
- I found no paper reporting a TalkNet/LoCoNet/Light-ASD-style model trained on dogs, livestock, primates or other mammals with a single microphone. I also found no published dataset of multi-dog videos with verified per-bark caller labels.
- I could not get quantitative multi-instance results from AVATAR or CI-AVL.

## Q4. What context modelling gives the largest gains, and does it apply when many candidates are tiny?

### Takeaway
Long temporal context (seconds) and joint modelling of several candidates each add roughly 1–6 mAP on AVA. Temporal length matters most: going from 20 to 200 frames adds 5.4 mAP in LoCoNet. Graph or long-span methods (SPELL, STHG) give the largest jumps on top of weak per-face features. All of these gains were measured with ≤3 sizeable faces. With many tiny candidates the per-candidate evidence is weak, so inter-candidate normalisation ("only one or few speak at once") and long temporal smoothing are the parts most likely to transfer.

### Cited Findings
- **LoCoNet ablations on AVA:**
  - Temporal length: T = 20 / 100 / 200 frames gives 87.8 / 92.8 / 93.2 mAP; 400 frames runs out of memory.
  - Number of candidates: S = 1 / 2 / 3 gives 93.2 / 94.6 / 95.2.
  - Context modules: LIM alone +1.3, SIM alone +1.2, both +2.4 over the no-context baseline.
  - Context blocks: 0 → 3 blocks gives 92.8 → 95.2.
  - Inter-speaker receptive field: k = 7 is best (95.2); larger k adds compute (up to 12.1 GFLOPs) for no gain.
  - Source: [LoCoNet arXiv v2](https://arxiv.org/html/2301.08237v2)
- **LoCoNet multi-face gain:** with 3 visible faces, LoCoNet scores 87.4 mAP, +3.0 over the prior best. Its small-face gain is marginal: 77.8 vs Light-ASD's 77.5. — [LoCoNet arXiv v2](https://arxiv.org/html/2301.08237v2)
- **SPELL:** graph reasoning over about 90 s of context lifts per-face features from 88.0 → 94.2 (ResNet18) and 89.3 → 94.9 (ResNet50) AVA mAP. On Ego4D, the heterogeneous graph in STHG goes from 71.3 to 75.7. — [GraVi-T](https://github.com/IntelLabs/GraVi-T)
- **Light-ASD:** scores each candidate alone with no relational context and still reaches 94.1. It acknowledges that this depends on reliable per-candidate features, and its accuracy drops as the number of faces grows. — [Light-ASD paper](https://arxiv.org/html/2303.04439)
- **D²Stream (2025):** separates cross-frame temporal modelling from within-frame speaker discrimination, and reports this as the route to 95.6 mAP. — [D²Stream](https://arxiv.org/html/2512.19130v1) (snippet)

### Inferences
- The largest relative gains (SPELL's +6 mAP) come when per-candidate features are weak and context fills in. That is the project's regime, which suggests a second-stage model over per-dog pulse-locked motion scores. Such a model would combine (a) temporal context across a bark bout (consecutive pulses usually come from the same dog), (b) softmax or competition across the dogs visible at each pulse, and (c) track continuity. It may add more than a better per-box feature extractor would.
- Inter-candidate modules in LoCoNet are designed for S = 3. With 2–30 dogs, a graph or set formulation (SPELL-like nodes per track per pulse, with edges across time and co-visible dogs) scales better than a fixed-S convolution.
- Tiny candidates gain little from better visual encoders (LoCoNet's small-face gain is only +0.3). That favours cheap motion features plus context reasoning over heavy crop CNNs.

### Gaps
- No ASD paper evaluates more than about 3–5 simultaneous candidates or very tiny targets in the 20–40 px range, so how these gains scale to 30 candidates is unknown.

## Q5. What would training an ASD-style model for dogs require?

### Takeaway
Human ASD models are trained on tens of hours of densely labelled face tracks (AVA-ActiveSpeaker, from movies), or with self-supervised synchrony, where shifted audio provides negatives for free. A dog version would need per-pulse or per-interval caller labels on many multi-dog clips. A cheaper route would mix self-supervised sync pretraining (shifted audio, other-dog crops as negatives) with a small verified evaluation set. Identity-based shortcuts should be avoided, given V33DA's transfer result.

### Cited Findings
- **SyncNet** learns from unlabelled video, building negatives by randomly shifting audio against video, and transfers to ASD. — [Oxford ORA](https://ora.ox.ac.uk/objects/uuid:6bdd4768-6fbd-40ac-8efc-edca8a0325b3); [survey](https://arxiv.org/pdf/2005.03201)
- **Synchformer** pretrains segment features contrastively, then trains the offset classifier, on LRS3, VGGSound or AudioSet. Its generic-sound accuracy (Acc@1 about 44–47 on VGGSound-Sparse) is much lower than on speech (86.6 on LRS3). — [Synchformer GitHub](https://github.com/v-iashin/Synchformer)
- **Afouras 2020** learns AV objects from unlabelled video with no detector. — [arXiv 2008.04237](https://arxiv.org/abs/2008.04237)
- **Light-ASD training recipe:** Adam, 30 epochs, lr 1e-3, temperature-scaled softmax loss, and a visual auxiliary loss weighted 0.5 so the visual stream cannot be ignored. Trained end-to-end on AVA with no pretraining. — [Light-ASD paper](https://arxiv.org/html/2303.04439)
- **BIAS** uses weighted cross-entropy losses per modality to keep each stream informative. — [BIAS arXiv](https://arxiv.org/html/2412.05150v1)
- **V33DA labelling:** caller ground truth was obtained with on-body accelerometers (33,625 events, 10 birds). It is evaluated with session-disjoint, new-cohort and leave-one-individual-out splits. — [V33DA arXiv](https://arxiv.org/abs/2610.38109)
- **Ego4D egocentric challenge:** the challenge papers highlight overlapping speech, single-channel recording and dynamic scenes as core difficulties. — [Ego4D AV-ASD ensembling paper, arXiv 2508.10580](https://arxiv.org/pdf/2508.10580) (snippet); [Whiterose ASRU paper](https://eprints.whiterose.ac.uk/204202/1/ASRU_AV-ASD_DeiT_cr.pdf) (snippet)

### Inferences
**Negatives a dog model would need:**
- Temporally shifted audio on the same dog's box: the SyncNet/Synchformer style, which forces true timing to be learned.
- Other dogs' boxes at the same pulse: the ASD style, which forces discrimination between candidates.
- Non-barking dogs in high-motion states (running, shaking, play) as hard negatives.
- The existing synthetic multi-dog composites already produce the second type with free labels.

**Labels:**
- AVA-scale dense labels are unrealistic. The pulse detector gives 10 ms anchors, so labels could be per-pulse "which track". They could come from single-dog clips composited into multi-dog scenes (as now), plus a small real multi-dog set verified by hand or by a close-mic/accelerometer setup, following V33DA's use of an on-body sensor as reference.

**Evaluation:**
- Split by dog individual and by recording session (leave-one-dog-out), as V33DA does, to keep the model from learning a dog's voice instead of AV synchrony.
- Report abstention and coverage alongside accuracy, which matches the project's existing precision/coverage framing.

**Model shape:**
- A Light-ASD-sized model per dog track, with a box-motion or optical-flow input instead of a face, MFCC or log-mel input aligned to pulses, and a SPELL-style graph over tracks and pulses. This is cheap enough to run at 2–30 dogs.

### Gaps
- I could not retrieve AVA-ActiveSpeaker dataset size and labelling statistics directly in this session; they would need to be cited from the AVA-ActiveSpeaker paper.
- I found no study of how much labelled data an ASD model needs to transfer to a new domain or species (no learning-curve results).
- I found no published synthetic-composite training approach for animal caller attribution to compare with the project's composites.
