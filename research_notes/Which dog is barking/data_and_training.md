# Data and self-supervised training for "which dog is barking" (multi-dog AV attribution)

Scope note: research run 2026-11-23, 17 tool calls. Several dataset-level counts (Epic-Sounds, YouTube-8M, Kinetics, AVSBench dog subset, VGGSound-Sparse class list) could not be verified from primary sources in this run. They are listed under Gaps and should not be filled in from memory.

## Q1. Which datasets have dog-barking video with the dog visible, how large are they, what licences apply, and how often is the bark off-screen?

### Takeaway
AudioSet and VGGSound are the only large, realistic sources, together holding roughly 10^4 dog clips. Both are distributed as YouTube IDs, so link rot applies, and both carry heavy audio-visual misalignment: VGGSounder estimates that about 48% of VGGSound samples are modality-misaligned. Expect to filter hard, using YOLO with exactly one dog box plus a bark detector that fires, and still to hand-verify a test set. Dog-emotion video datasets with audio (CREMD, a Mendeley set) are tiny, have no bark timing labels, and are not suitable for training.

### Cited Findings
**AudioSet (weak labels)**
- The AudioSet "Dog" class has 13,705 videos (37.9 h): eval 230 (0.6 h), balanced train 273 (0.8 h), unbalanced train 13,202 (36.5 h). Google rates the class "high quality" (10/10 of a random sample correct) but warns the unbalanced train set may be markedly lower quality. The per-child-class counts (Bark, Yip, Howl, Bow-wow, Growling, Whimper (dog)) live on their own ontology pages and were not fetched. — [AudioSet Dog page](https://research.google.com/audioset/dataset/dog.html)

**AudioSet strong (temporally-strong) labels**
- The strong labels have about 0.1 s resolution. The training file covers 103,463 excerpts with 934,821 events, and the evaluation file covers 16,996 excerpts. Released May 2021 under CC BY 4.0. Annotators drew start/end times on spectrograms. — [AudioSet strong download](https://research.google.com/audioset/download_strong.html); [Hershey et al. ICASSP 2021](https://arxiv.org/pdf/2105.07031.pdf)
- The paper describes the strong training subset as about 67k clips, against about 1.8M weakly labelled clips. Fine-tuning on weak plus strong data raised ResNet-50 d′ from 1.13 to 1.41 (an earlier arXiv version reports 1.39). — [Hershey et al.](https://ar5iv.arxiv.org/html/2105.07031); [Google Research pub](https://research.google/pubs/the-benefit-of-temporally-strong-labels-in-audio-event-classification/)
- Relevance: strong labels give real bark onsets and offsets. These can serve as ground truth for the bark-interval detector and as "bark present at time t" anchors for synchrony training, but they say nothing about visibility.

**VGGSound**
- VGGSound has about 200k 10 s YouTube clips in 309 classes, with at most 2 clips per video. The paper's class list shows "dog barking (767)"; whether that is the total or the test count is not stated in the snippet. — [VGGSound paper](https://arxiv.org/pdf/2004.14368)
- Dog-related labels in VGGSound / VGGSounder include dog barking, dog bow-wow, dog baying, dog growling and dog whimpering. — [VGGSounder project page](https://vggsounder.github.io/)
- Licence: the HF mirror metadata states CC BY 4.0 for the annotations, with video copyright remaining with the original owners. Distribution is YouTube ID + start second + label + split, so you download the media yourself (link rot). — [HF Loie/VGGSound README](https://huggingface.co/datasets/Loie/VGGSound/blob/main/README.md?code=true)
- Synchformer filtered VGGSound from about 200k to about 186k usable videos, and AudioSet from about 2M to about 1.6M. This gives a rough indication of availability and filter attrition in 2024. — [Synchformer](https://arxiv.org/html/2401.16423v1)
- **VGGSounder (ICCV 2025)** re-annotates the VGGSound test set as multi-label, tagging each label as audible, visible or both. It provides modality-aligned subsets plus meta-labels for background music, voice-over and static images. It reports that **about 48% of VGGSound samples are modality-misaligned**. It gives no dog-specific statistics. Code: github.com/Bizilizi/VGGSounder. — [VGGSounder page](https://vggsounder.github.io/); [arXiv 2508.08237](https://arxiv.org/pdf/2508.08237)

**AVSBench**
- AVSBench-object has 5,356 videos with 12,972 pixel-annotated frames in 23 categories (humans, animals, vehicles, instruments). AVSBench-semantic has 70 categories; sources disagree on whether it has 11,356 or 12,356 videos. The videos are 5 s CC-licensed YouTube clips, and the dataset is CC BY-NC 4.0 (non-commercial). — [AVSBench project](https://opennlplab.github.io/AVSBench); [AVS paper](https://arxiv.org/pdf/2207.05042); [AVSS paper](https://arxiv.org/pdf/2301.13190)
- Relevance: AVSBench provides pixel masks of the sounding object. A dog subset, if present, would be a small but rare source of "visible sounding dog" ground truth for evaluation. The dog count was not verified.

**Animal Kingdom (CVPR 2022)**
- Animal Kingdom has 50 h of annotated video for grounding, 30K sequences for action recognition and 33K pose frames, across 850 species. The tasks are visual-only, and the sources found do not mention audio. — [Animal Kingdom paper](https://openaccess.thecvf.com/content/CVPR2022/html/Ng_Animal_Kingdom_A_Large_and_Diverse_Dataset_for_Animal_Behavior_CVPR_2022_paper.html); [project page](https://sutdcv.github.io/Animal-Kingdom)

**Dog emotion / behaviour datasets with audio (2024–2026)**
- **CREMD (arXiv Feb 2026)** has 923 clips averaging 15.8 s from YouTube, Instagram, TikTok and Pexels. Only 119 of them are the context+audio version. The authors note that "clean dog audio was scarce". The paper has no bark or vocalization labels and does not report dogs per clip. Release is promised to academics under non-commercial terms. — [CREMD](https://arxiv.org/html/2602.15349v1)
- **Mendeley "A Real World Dataset of Canine Emotions Using Video and Audio"** has about 127 AV recordings (Mangalore) with 4 emotion classes. — [Mendeley](https://data.mendeley.com/datasets/5g5hg9hrkv/2)
- **EmotionalCanines (ACM MM 2025)** is audio-only: 1,400 bark sequences, 35 min, 2 breeds. — [paper PDF](https://kenzhu2000.github.io/papers/acmmm25-dogemo.pdf)

**Off-screen sounds in general**
- Owens & Efros note that "in many videos the sounds occur off-screen", which limits the accuracy of self-supervised alignment. — [Owens & Efros ECCV 2018](https://ar5iv.arxiv.org/html/1804.03641)

### Inferences
- A practical candidate pool is AudioSet Dog/Bark (about 13.7k videos) plus VGGSound's dog classes (high hundreds to low thousands per class). After expected link rot (Synchformer lost about 7–20% to filtering) and the AV-misalignment rate (about 48% misaligned on VGGSound overall), plan for perhaps 30–50% of downloaded dog clips to be usable "bark with exactly one visible dog". This figure is an extrapolation, not a measured dog-specific number.
- A cheap automatic filter combines three checks: (a) the PANNs Cnn6 bark interval fires; (b) YOLO finds exactly one dog track covering at least 80% of the bark interval; (c) no detection of static image or voice-over, or use VGGSounder's meta-labels where available. This filter defines "single visible dog barking" clips that are the raw material for synthetic composites.
- Use AudioSet strong-label bark segments to validate the bark detector and to choose positive-time windows. Strong labels are CC BY 4.0, which is useful for licensing clarity.
- AVSBench is CC BY-NC, so keep it eval-only if commercial use is ever planned.

### Gaps
- No exact per-class counts were verified for VGGSound dog bow-wow, growling, howling, whimpering or baying, or for AudioSet's Bark child class. Fetch each `research.google.com/audioset/dataset/<class>.html` page and the VGGSound CSV.
- No verified number for "how often exactly one dog is visible" or "how often the bark is off-screen" in dog classes specifically. VGGSounder's visible/audible tags on the test set could answer this for the test split; this was not computed.
- Epic-Sounds (egocentric kitchen audio, not expected to contain dogs), YouTube-8M (video-level labels, features only, so raw audio needs re-download) and Kinetics (no "dog barking" action class known; not verified) were not checked in this run.
- No public dataset of real multi-dog videos with per-dog bark attribution labels was found. This appears to be a genuine gap in the field.
- AVSBench dog subset size is unverified (it is in the per-category figure of the AVS paper).

## Q2. Which self-supervised AV synchrony recipe best fits "which of N crops is synchronized with this audio"?

### Takeaway
The closest-fitting recipe is a contrastive / multiple-choice synchrony objective over per-dog crops. Use Korbar-style in-video hard negatives with a curriculum, plus Owens & Efros-style time-shifted negatives, at Synchformer-like 0.64 s segment granularity. Score with an InfoNCE over the N candidate crops (as in TalkNCE / active-speaker detection) rather than a binary aligned/not-aligned head. Off-the-shelf Synchformer features can serve as a frozen baseline, including its "synchronizability" output for abstention.

### Cited Findings
- **Owens & Efros 2018:** a binary aligned/misaligned classifier on 4.2 s clips. Negatives are the same video with audio shifted by 2.0–5.8 s, and half the training clips are aligned. Training used about 750k AudioSet videos, batch 15 on 3 GPUs, 650k iterations (about 17 days). Held-out alignment accuracy is 59.9% against 50% chance, and humans score 66.6% ± 2.4%. Augmentation is random crop and flip. The paper deliberately requires motion analysis rather than single-frame semantics. Downstream uses include sound-source localization and on/off-screen separation. — [ar5iv 1804.03641](https://ar5iv.arxiv.org/html/1804.03641); [ECCV paper](https://openaccess.thecvf.com/content_ECCV_2018/html/Andrew_Owens_Audio-Visual_Scene_Analysis_ECCV_2018_paper.html)
- **Korbar, Tran & Torresani (NeurIPS 2018, AVTS):** hard negatives are out-of-sync segments from the same video. Adding them from the start made optimization very difficult. The curriculum adds them later (around epoch 40–50), and the best mix was 25% hard and 75% easy (different-video) negatives. — [arXiv 1807.00230](https://arxiv.org/abs/1807.00230)
- **Synchformer (Iashin, Xie, Rahtu, Zisserman, ICASSP 2024):** 0.64 s segments. Stage I is segment-level AV contrastive pretraining of the feature extractors; Stage II trains a transformer that classifies the offset into 21 classes (−2 s to +2 s, 0.2 s steps).
  - Compute (Stage I + II, GPU-hours): VGGSound about 0.5k + 2.1k; AudioSet about 4.2k + 4.4k; LRS3 0.4k + 0.6k, on 16–32 AMD MI250.
  - Acc@1 on VGGSound-Sparse: 46.8 (AudioSet-trained) and 43.7 (VGGSound-trained), against 33.5 for SparseSync. On the clean subset: 54.6 and 52.9.
  - Synchronizability prediction AUROC is 0.83.
  - VGGSound-Sparse is 12 "sparse-cue" classes, about 600 videos (542 after filtering, 439 in "clean").
  - Code: github.com/v-iashin/Synchformer.
  — [Synchformer](https://arxiv.org/html/2401.16423v1); [GitHub](https://www.github.com/v-iashin/Synchformer)
- **SparseSync (predecessor):** learnable query selectors; required dense-cue pretraining and was memory-heavy end-to-end. — [arXiv 2210.07055](https://arxiv.org/pdf/2210.07055); [Synchformer summary](https://arxiv.org/abs/2401.16423)
- **Active speaker detection (ASD), the closest task analogue:**
  - TalkNet (ACM MM 2021) uses audio-visual cross-attention with short- and long-term temporal modelling. — [TalkNet](https://www.arxiv.org/pdf/2107.06592v1)
  - LoCoNet (CVPR 2024) interleaves long-term intra-speaker and short-term inter-speaker modelling, reaching 95.2 mAP on AVA-ActiveSpeaker. It is notably strong with small faces or many faces. — [LoCoNet](https://arxiv.org/abs/2301.08237v2)
  - TalkNCE adds an InfoNCE loss on pre-fusion audio and visual embeddings (synced = positive, mismatched = negative), applied only to active segments, and raises LoCoNet to 95.5. — [TalkNCE](https://arxiv.org/html/2309.12306v1)

### Inferences
- "Which of N crops" is structurally ASD with dogs: N tracked dog crops and one audio stream. Recommended objective: for each bark-active audio window, compute a softmax over {crop_1..crop_N, "none/off-screen"} with InfoNCE. The positive is the source dog's crop. Negatives are (i) the other dogs' crops in the same composite, i.e. the hard "same-time, other-crop" negative; (ii) the same dog's crop shifted by ±0.4–2 s, a Korbar/Owens in-video negative; and (iii) crops from other videos, the easy negative. Follow Korbar's curriculum: start mostly easy, then move to about 25% hard.
- Use Synchformer's 0.64 s segment scale, since barks are sparse, short pulses like the "sparse cue" classes. Frozen Synchformer audio and visual segment encoders can provide a strong no-training baseline. Run them on each dog crop and pick the crop with the highest sync score or lowest predicted |offset|, abstaining when synchronizability is low.
- Compute fit on one RTX 4090: full Synchformer-scale pretraining (thousands of MI250 GPU-hours) is out of reach. Fine-tuning a small head on frozen features over about 10^4 clips is realistic; this is an estimate from the reported GPU-hours, not a measured number. The Owens & Efros recipe (17 days on 3 GPUs of 2018 vintage) is also heavy if done from scratch.
- Include an explicit "none of the crops" class. It is needed because about half of in-the-wild clips are modality-misaligned, and it preserves the project's abstention behaviour.

### Gaps
- Not verified: AVSlowFast and PEAVS details (PEAVS is a perceptual AV-sync quality metric, not a training recipe; not fetched). VGGSound-Sparse class list (whether it includes dog barking) could not be extracted.
- No published result applying any of these recipes to animal vocalizers or multi-animal attribution was found.

## Q3. How do you build synthetic multi-source training data without shortcuts, and what is known about the synthetic-to-real gap?

### Takeaway
Mix-and-Separate (Sound of Pixels) and co-separation are the canonical composite-training literature. Co-separation explicitly documents that Mix-and-Separate degrades when training clips themselves contain multiple sources. No dedicated study of shortcut artifacts in tiled AV composites was found, so the anti-shortcut checklist below is derived reasoning, not cited best practice.

### Cited Findings
- **Sound of Pixels (Zhao et al., ECCV 2018):** Mix-and-Separate sums audio from separate videos and trains the model to recover each source conditioned on visual features. It is evaluated on synthetic mixtures (NSDR/SIR/SAR). The authors note that these metrics poorly reflect perceived quality and add user studies. — [Sound of Pixels](https://arxiv.org/pdf/1804.03160)
- **Co-Separation (Gao & Grauman, ICCV 2019):** Mix-and-Separate struggles when training videos already contain multiple sources. Co-separation reaches 4.26 SDR against 1.68 for AV-Mix-and-Separate on an AudioSet test. — [Co-Separation](https://arxiv.org/pdf/1904.07750)
- **Mix and Localize (Hu, Chen, Owens, CVPR 2022):** jointly separates and localizes multiple sources using a contrastive-random-walk formulation. Evaluated on MUSIC and VoxCeleb2, where it beats other self-supervised methods on multi-source localization. Whether its mixtures were synthetic was not confirmed in this run. — [CVPR page](https://openaccess.thecvf.com/content/CVPR2022/html/Hu_Mix_and_Localize_Localizing_Sound_Sources_in_Mixtures_CVPR_2022_paper.html); [GitHub](https://github.com/hxixixh/mix-and-localize/blob/master/README.md)
- **Owens & Efros** designed the sync task to force motion analysis rather than single-frame semantics. This is the same principle needed to stop a model from recognizing "the barking-looking dog" instead of the synchronized one. — [ar5iv 1804.03641](https://ar5iv.arxiv.org/html/1804.03641)

### Inferences (anti-shortcut recipe; not directly sourced)
- **Panel boundaries:** do not train on tiled panels with fixed positions. Per sample, randomize position, scale and order. Better, crop each dog via its YOLO box and feed crops independently, so the model never sees panel layout. Randomize which slot holds the true source.
- **Same-source distractors:** use the same dog clip, time-shifted, as a distractor crop. This removes appearance, breed and camera-identity cues entirely, so only temporal sync can separate it.
- **Non-barking distractors that move:** include distractor dogs that are barking in their own original audio (removed from the mix) as well as dogs that are panting or moving. Otherwise "the dog whose mouth moves" is a shortcut.
- **Per-clip camera shake / codec / resolution:** re-encode every crop with the same codec, bitrate and resize. Apply random independent blur and JPEG to all crops. Stabilize or apply random shake to all crops so shake is not source-specific.
- **Audio gain:** loudness-normalize each source before mixing, then apply random gains independently of which source is the target. Sometimes make the target quieter than the distractor's leftover audio. Also add mixtures where the distractor's own bark audio is present but its crop is time-shifted (a pure sync test).
- **Audio leakage:** each original clip's audio has its own room tone, noise floor and codec signature. If the target crop came from the same video as the dominant room tone, a model can match "background noise style" to "video style". Mitigate by mixing in background noise from unrelated clips and by including "audio from video A, crop from video A but shifted" negatives.
- **Synthetic-to-real gap:** reserve real multi-dog footage (even 50–200 clips) purely for evaluation. Report synthetic and real separately, since the cited separation literature shows synthetic-mixture metrics do not transfer cleanly (co-separation result; SoP's metric caveat).

### Gaps
- No paper was found that quantifies shortcut learning from tiled AV composites or panel-boundary artifacts specifically.
- Visual voice activity detection trained on synthetic mixtures and MixIT were not researched in this run.

## Q4. How can real data be labelled cheaply, and how many labelled clips are needed for a trustworthy precision estimate?

### Takeaway
Use ELAN for tier-based per-dog bark timelines, or Label Studio 1.20+ for synced video, audio and spectrogram with model pre-annotations. Precision at roughly ±5 points needs about 370 attributed (non-abstained) bark events, and about 95 at ±10. Count attributed events, not clips, and cluster by video when computing intervals.

### Cited Findings
- **ELAN** uses a tier-based model for multi-level, multi-participant annotation of time-based media. With video it tries to show the waveform from the video's audio track (a separate WAV is more accurate). One tier per dog track is natural. — [ELAN manual](https://www.mpi.nl/tools/elan/docs/manual/Sec_Media_Files_and_Annotation_Files.html); [Wikipedia](https://en.wikipedia.org/wiki/ELAN_software)
- **Label Studio 1.20.0** added a `sync` parameter that aligns time series with audio and video, plus spectrogram views. Audio timelines support region labelling with pre-filled boundaries from model predictions. — [Label Studio 1.20 release blog](https://labelstud.io/blog/label-studio-1-20-0-spectrograms-time-series-sync-playground-2-0-and-jsonl-support); [Label Studio SED guide](https://labelstud.io/learning-center/how-to-build-a-labeling-tool-for-sound-event-detection-with-spectrogram)
- **CVAT** is strong for frame-by-frame video boxes, but its audio support is only described by low-quality sources. — [comparison site (weak)](https://wifitalents.com/best/video-labeling-software/)

### Inferences
- **Cheap workflow:** pre-populate bark intervals and pulses (from the existing detector) and dog track IDs (from YOLO+tracker). The annotator then only picks which track ID barked, or "off-screen / unsure", per bark pulse or interval. This is a multiple-choice click, not boundary drawing. Label Studio with pre-annotations or a small custom UI fits this. Have 2 annotators label a subset of about 20% and report agreement (Cohen's κ).
- **Sample size** (normal approximation, n ≈ z²·p(1−p)/E²; use the Wilson interval in practice):
  - At p ≈ 0.6: ±10 pts needs about 92 attributed events, ±7 about 188, ±5 about 369.
  - To show precision beats a chance of 0.42 when the true value is 0.62, one-sided α=0.05 at 80% power needs roughly 40–50 attributed events.
  - Events within a video are correlated. Bootstrap over videos (cluster bootstrap) and aim for ≥30–50 distinct videos.
  - At 25–31% coverage, 370 attributed events means about 1,200–1,500 bark events in total.
- **Active learning:** label clips where the model's top-two crop scores are close (margin sampling) or where the sync and heuristic cues disagree. Always keep a separate random-sampled test set so the precision estimate is unbiased; active-learned samples are biased toward hard cases.

### Gaps
- No primary source was fetched for annotation throughput (minutes per clip) or for CVAT's current audio features.
- No literature was found on active learning specifically for AV source attribution.

## Q5. Which metrics and protocols should evaluate attribution with abstention, and how should results be reported against chance?

### Takeaway
Report risk–coverage (or precision–coverage) curves with AURC, and optionally AUGRC, the 2024 critique-fixed variant. Report precision at fixed coverages (for example 25%, 50%, 100%). Always plot the per-event chance baseline (1/N_visible dogs averaged over events) and an "oracle-ranking" upper bound. Use bootstrap CIs clustered by video.

### Cited Findings
- **Selective classification (Geifman & El-Yaniv 2017):** performance is defined via coverage and selective risk (risk normalized by coverage), and the full trade-off is the risk–coverage curve. — [Selective Classification for DNNs](https://ar5iv.arxiv.org/html/1705.08500)
- **AURC and E-AURC (Geifman et al. 2018)** are the standard summaries. A 2024 paper argues AURC poorly aggregates working-point risk and proposes **AUGRC**, interpretable as the average risk of undetected failures. — [Overcoming Common Flaws in Selective Classification Evaluation](https://arxiv.org/html/2407.01032v2)
- Finite-sample theory for AURC estimation exists (Zhou et al. 2024). — [arXiv 2410.15361](https://arxiv.org/pdf/2410.15361v1)
- Synchformer reports AUROC for "is this clip synchronizable at all" (0.83). This is an analogous metric for an abstention gate. — [Synchformer](https://arxiv.org/html/2401.16423v1)
- ASD convention is mAP over face tracks on AVA-ActiveSpeaker (LoCoNet 95.2). — [LoCoNet](https://arxiv.org/abs/2301.08237v2)

### Inferences
- **Chance baseline:** the current "chance about 42%" should be computed per event as the mean of 1/N_visible over attributed events. Selection can shift it: if the model abstains more on 3-dog scenes, the chance rate of the accepted subset rises. So report chance on the *same accepted subset*, and report lift = precision − chance_subset, with a cluster-bootstrap CI.
- **Also report:**
  - (i) a random-scorer baseline curve, which is flat at chance;
  - (ii) a "largest/closest dog" heuristic baseline, likely strong on real data;
  - (iii) the heuristic pulse_motion cue (60–65% at 25–31% coverage) as the existing baseline;
  - (iv) mAP-style per-track ranking for comparability with ASD work.
- **Separate abstention reasons:** report "no visible source / off-screen" as its own class. The metrics should cover both (a) the accuracy of detecting off-screen barks and (b) attribution precision given a decision.
- **Report synthetic and real results separately**; never pool them.

### Gaps
- No dog- or animal-specific AV attribution benchmark or evaluation protocol was found.
- Conformal/selective-risk-control methods (for example, guaranteeing precision ≥ target with probability 1−δ) were not researched in this run; they would be a natural next step.
