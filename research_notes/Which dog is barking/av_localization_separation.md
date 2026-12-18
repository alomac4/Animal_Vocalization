# Audio-visual sound source localization and separation: telling WHICH same-class object (dog) is sounding

Scope note: these notes come from about 20 search and fetch calls made on 2026-11-23. Numbers were checked against arXiv HTML pages or search-result extracts of primary papers wherever possible. Items marked "not re-verified" come from search snippets only. Project context: one phone microphone (mono), 2–30 YOLO-tracked dogs, an existing bark-interval detector and pulse detector, and a current pulse-locked box-motion cue at 60–65% precision and 25–31% coverage (chance about 42%).

## Q1. How do the main method families perform (Sound of Pixels, Sound of Motions, Co-Separation, AV object separation, self-supervised localization such as Attention10k/LVS/EZ-VSL/SLAVC/SSL-TIE/Mix-Localize/DMT, AVSBench/AVSegFormer, SAM-based AVS, 2024–2026)?

### Takeaway
Almost all of these methods are category-level. They learn "what a dog looks like when the audio contains a dog sound." On standard benchmarks the best static-frame audio-visual (AV) localizers reach only about 34–40% CIoU on VGG-SS, and a vision-only model beats them. The only families with demonstrated instance-level ability are those that use motion or temporal cues: Sound of Motions, TAVLO in 2025, video-level AV instance segmentation (AVISM, 2025), and active-speaker detection. Even these still fail most often when several same-category objects are present.

### Cited Findings
- **Sound of Pixels / PixelPlayer (Zhao et al., ECCV 2018).** Mix-and-Separate trains on synthetic sums of solo videos and predicts a per-pixel spectrogram mask. It is appearance-based, using a few frames pooled. The code is public (PyTorch, "1–4 GPUs", frames at 8 fps, audio at 11,025 Hz). — [ECCV paper](https://openaccess.thecvf.com/content_ECCV_2018/papers/Hang_Zhao_The_Sound_of_ECCV_2018_paper.pdf); [GitHub](https://github.com/hangzhaomit/sound-of-pixels)
- **Sound of Motions (Zhao et al., ICCV 2019)** adds dense-trajectory motion features. On same-instrument duets (SDR, dB) it scores, against Sound of Pixels: violin 6.33 vs 1.95, cello 5.48 vs 2.62, congas 5.21 vs 2.90, erhu 6.13 vs 1.67, xylophone 6.50 vs 3.56. The authors say motion is "crucial for separating the same instruments". — [arXiv 1904.05979](https://arxiv.org/pdf/1904.05979); [ICCV PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhao_The_Sound_of_Motions_ICCV_2019_paper.pdf)
- **Music Gesture (Gan et al., CVPR 2020)** uses body and finger keypoints. On same-instrument duets it reports, against Sound of Motions: trumpet 4.9 vs 1.8, flute 5.3 vs 1.5, piano 3.8 vs 0.8, violin 6.7 vs 6.3, cello 6.1 vs 5.4. Its setup differs from the Sound of Motions paper, so the numbers are not directly comparable. — [arXiv 2004.09476](https://arxiv.org/pdf/2004.09476)
- Keypoint-based approaches "are limited to sounds resulting from human motion". One 2022 paper found that optical-flow and dynamic-image motion representations "do not provide significant gain over the pure appearance-based methods" in its separation setting. — [Zhu & Rahtu, WACV 2022](https://openaccess.thecvf.com/content/WACV2022/papers/Zhu_Visually_Guided_Sound_Source_Separation_and_Localization_Using_Self-Supervised_Motion_WACV_2022_paper.pdf) (via search snippet, not re-verified)
- **Co-Separation (Gao & Grauman, ICCV 2019)** works with detected objects. An Open Images detector trained on about 30k images of 15 categories proposes object crops, and the model learns object-level sounds from unlabeled multi-source videos. Training is limited to at most two object categories. It reports state-of-the-art results on MUSIC, AudioSet and AV-Bench. The design is object-proposal-based but category-driven. — [arXiv 1904.07750](https://arxiv.org/abs/1904.07750); [GitHub](https://github.com/rhgao/co-separation); [supp](https://cs.utexas.edu/%7Egrauman/papers/coseparation-iccv2019-supp.pdf)
- **Mix and Localize (Hu et al., CVPR 2022).** The model predicts k=2 audio embeddings from a mixture and matches them to image regions through a cycle-consistent random walk, with no labels and ResNet-18 encoders. Reported results (CAP / PIAP / AUC / CIoU): MUSIC-Synthetic 34.0/39.7/20.2/21.3, MUSIC-Duet 47.4/53.9/21.2/26.3, VoxCeleb2 mixtures 20.1/35.4/14.2/17.4. The paper says "the model fails more often when the gender of the two speakers is the same", which is the same-class analogue. — [arXiv 2211.15058](https://arxiv.org/html/2211.15058); [project](https://hxixixh.github.io/mix-and-localize)
- **Class-aware Sounding Objects Localization (Hu et al., arXiv 2021, TPAMI line).** Results: MUSIC-Synthetic CIoU@0.3 32.3, AUC 23.5, NSA 98.5; MUSIC-Duet 30.2 / 22.1 / 83.1; VGGSound-Synthetic 13.4 / 17.9 / 94.1. The authors state that the method "cannot determine which specific instance is producing sound" when several instances of the same category appear, and they propose motion and temporal cues across frames as the fix. — [arXiv 2112.11749](https://arxiv.org/html/2112.11749); [code](https://gewu-lab.github.io/CSOL_TPAMI2021/)
- **Coarse-to-fine multiple sound source localization (Qian et al., ECCV 2020)** is a two-stage category-then-alignment approach, aimed at mixtures of *different* categories. — [arXiv 2007.06355](https://arxiv.org/abs/2007.06355)
- **Self-supervised single-frame localizers on VGG-SS (CIoU / AUC)**, as tabulated in a 2024 bias study: Attention10k (CVPR 2018) 18.5/30.2; LVS/"Hardway" (CVPR 2021) 34.4/38.2; EZ-VSL (ECCV 2022) 34.38/37.70; SSPL (CVPR 2022) 33.9/38.0; SLAVC (NeurIPS 2022) 37.22/39.46; SSL-TIE (ACM MM 2022) 38.6/39.6; FNAC (CVPR 2023) 39.5/39.66. DMT, which is semi-supervised, reaches 48.80/45.76 but "was trained on about 80% of the test data". — [Unveiling Visual Biases, arXiv 2409.06709 (ECCV 2024 workshop)](https://arxiv.org/html/2409.06709)
- **LVS ("Localizing Visual Sounds the Hard Way", CVPR 2021)** mines hard negatives from background regions of the same image. Its VGG-SS annotation annotates each instance separately when several same-category instances appear, and annotators check the video to decide which one sounds. — [arXiv 2104.02691](https://ar5iv.labs.arxiv.org/html/2104.02691)
- **Multi-source grouping or instance methods.** These include AVGN (Audio-Visual Grouping Network, CVPR 2023), a 2024 method for localizing sources from mixtures without prior source knowledge, and a 2024 multi-scale multi-instance localization and segmentation method built on EZ-VSL's MIL contrastive loss. All target mixtures of *different* categories. — [AVGN 2303.17056](https://arxiv.org/html/2303.17056v1); [2403.17420](https://arxiv.org/pdf/2403.17420); [2409.00486](https://arxiv.org/html/2409.00486v1)
- **AVSBench / AVS (Zhou et al., ECCV 2022)** defines S4 (single source) and MS3 (multi-source) pixel-mask subsets. — [arXiv 2207.05042](https://arxiv.org/html/2207.05042v1)
- MS3 mIoU snippets (not re-verified): AVSegFormer-R50 49.5; LightAVSeg (2026) 50.4; one table lists SAM-based SAMA-AVS at about 66.95 MS3 / 83.17 S4. SAVE (2024) beats SAMA-AVS on S4 by +2.53 to +3.58. — [LightAVSeg 2605.08805](https://arxiv.org/html/2605.08805); [SAVE 2407.02004](https://arxiv.org/pdf/2407.02004); [AV-SAM 2305.01836](https://arxiv.org/pdf/2305.01836)
- **AVIS / AVISeg (Guo et al., CVPR 2025)** is the first benchmark that explicitly asks for instance-level, tracked sounding objects. It has 926 videos averaging 61.4 s, 94,074 instance masks and 26 categories, including "Animal". On the test set, AVISM scores FSLA 42.78 / HOTA 61.73 / mAP 40.57, against the no-audio VITA baseline at 38.04 / 57.48 / 36.25. Audio therefore adds only about 4–5 points over a pure video instance segmenter. Training used 2 Quadro 6000 GPUs, batch size 1 and 48k iterations. Code: github.com/ruohaoguo/avis. — [arXiv 2310.18709](https://arxiv.org/html/2310.18709); [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Guo_Audio-Visual_Instance_Segmentation_CVPR_2025_paper.html)
- **TAVLO / AVATAR benchmark (arXiv 2507.04667, 2025)** has 5,000 videos and 80 categories, including a "Multi-entity" scenario of visually similar instances where only one sounds. Multi-entity CIoU / AUC: SLAVC 6.41/7.96, EZ-VSL (full) 6.96/8.40, SSL-TIE 5.50/7.12, and the temporal TAVLO model 12.08/12.69. In qualitative examples, baselines "often highlight non-sounding drums". TAVLO uses a ResNet-18 trained on a 10k VGGSound subset. — [arXiv 2507.04667](https://arxiv.org/html/2507.04667); [project](https://hahyeon610.github.io/Video-centric_Audio_Visual_Localization/)
- **OA-SSL (CVPR 2025)** uses MLLM-generated scene descriptions plus contrastive and region-isolation losses to separate sounding objects from similar-looking silent ones. It reports gains on MUSIC and VGGSound but no same-instance numbers in its abstract. Code: github.com/VisualAIKHU/OA-SSL. — [arXiv 2506.18557](https://arxiv.org/abs/2506.18557)
- **Robust AVS via audio-guided visual convergent alignment (2025)** explicitly targets "nearby visually similar but acoustically different objects" and shifts in sounding status. — [arXiv 2503.12847](https://arxiv.org/abs/2503.12847)
- **2026 benchmarks.** AVPS-360 has 230 recordings and 10.5 h of Ambisonics plus 360° video; it finds that existing AVIS methods "struggle with detection and identity association in long recordings with intermittent sound production". AVTrack is a human-centric AVIS benchmark that shows "significant performance degradation" in complex scenes. — [AVPS-360 2610.40480](https://arxiv.org/abs/2610.40480v1); [AVTrack 2606.02724](https://arxiv.org/pdf/2606.02724)

### Inferences
- For "which of N dogs", single-frame AV correspondence methods (Attention10k through FNAC, AVSegFormer, SAM-AVS) should be treated as category detectors. They add little over YOLO "dog" boxes, which the project already has.
- The useful idea from the literature is temporal: correlate audio with per-instance motion over time. Examples are Sound of Motions, Music Gesture, TAVLO, AVISM's video-level tracker and active-speaker detection. That is conceptually what the project's pulse-locked box-motion cue already does. The literature suggests a learned version over per-track crops (pose or keypoints, optical flow inside each box) is the right next step, not a scene-level heatmap model.

### Gaps
- I did not re-verify the IEr (2022) and DMT numbers beyond the tabulated VGG-SS figure, or current MS3 leaderboard values for AVSegFormer, SAMA-AVS and SAVE (snippet-level only).
- I did not find "Learning to separate object sounds by watching unlabeled video" (Gao, Feris & Grauman, ECCV 2018) metrics in this session. It is known to be category-level (NMF bases per object class), but that is not cited here.

## Q2. Which methods explicitly handle multiple same-category sources, and which benchmarks measure it?

### Takeaway
Few methods do, and the benchmarks that measure it are small or synthetic. They are MUSIC-Duet (same-instrument duets), VoxCeleb2 same-gender speaker mixtures, the AVATAR "Multi-entity" subset, AVISeg, binaural AVS-Synthetic / Habitat-AVS, and AVA-ActiveSpeaker (multiple people). Reported instance-level accuracy is low for general sounds: AVATAR Multi-entity CIoU 6–12%. It is high only for speech with visible faces: ASD mAP of about 94–95%.

### Cited Findings
- Same-instrument duet separation on MUSIC is the classic test. Sound of Motions improves SDR by roughly 2.5–4.5 dB over Sound of Pixels (see Q1 numbers). — [arXiv 1904.05979](https://arxiv.org/pdf/1904.05979)
- AVISeg's failure analysis states that sound localization is least accurate when several same-category objects sound, with examples including "multiple girls, tubas, **dogs**, or men", attributed to "similar audio signals from homogeneous sources". It also says multimodal LLMs "cannot separate same-category instances or pinpoint when each object sounds". — [arXiv 2310.18709](https://arxiv.org/html/2310.18709)
- **BiSID-AVS ("Which One Is Sounding?", arXiv 2611.06074, 2026)** evaluates multi-candidate subsets. Monaural baselines, including SAMA-AVS and AVISM given channel-averaged audio, reach mIoU 0.26–0.35 and instance-level accuracy mSILA 0.10–0.13 on Binaural AVS-Synthetic, and mIoU 0.45–0.48 with mSILA 0.11–0.14 on Habitat-AVS. Binaural BiSID-AVS reaches 0.70/0.61 and 0.90/0.86. The paper states that monaural semantic prompting "provides no explicit spatial evidence for distinguishing instances of the same class". Swapping the binaural channels collapses mIoU from 0.895 to 0.174. Limitations: one active source per segment, exactly two same-class objects in Habitat, simulated audio, and no code linked. — [arXiv 2611.06074](https://arxiv.org/html/2611.06074)
- **Active speaker detection** is the most mature same-class "who is vocalizing" task, scored on AVA-ActiveSpeaker mAP: TalkNet 92.3 (15.7M params); Light-ASD (CVPR 2023) 94.1 with about 1.0M params; LR-ASD (IJCV 2025) 94.5 with 0.84M params; LoCoNet 95.2, with +3.4% reported on multi-speaker cases. These models use per-face crop tracks plus temporal audio-visual sync. — [LoCoNet 2301.08237](https://arxiv.org/html/2301.08237v2); [Light-ASD 2303.04439](https://arxiv.org/pdf/2303.04439); [LR-ASD GitHub](https://github.com/airmeet/LR-ASD)
- One source says lightweight ASD models "exhibit limited discriminative capability in complex multi-speaker scenarios". — [D2Stream 2512.19130 (preprint)](https://arxiv.org/html/2512.19130v1)
- **Face-conditioned speech separation ("Looking to Listen", SIGGRAPH 2018)** separates the speech of a user-selected face from a mono mixture. It was trained on synthetic "cocktail parties" built by summing clean speech videos, which is the same recipe the project could apply to dogs. — [arXiv 1804.03619](https://arxiv.org/abs/1804.03619); [Google blog](https://www.research.google/blog/looking-to-listen-audio-visual-speech-separation/)

### Inferences
- The structure of ASD transfers directly: per-track crop sequence, audio window, then a binary "is this track vocalizing now?" score. Its 94%+ mAP depends on lip motion, which is tightly and causally linked to speech. Dog barks also produce visible jaw, head and chest motion, but at YOLO-box resolution with 2–30 dogs the visual signal is much weaker than a close-up face. A dog-ASD analogue trained on synthetic tiles is the most literature-supported design.
- With a single mono phone mic, binaural or spatial disambiguation (BiSID-AVS, AVPS-360) is unavailable. A phone with 2+ microphones exposing raw multichannel audio could change that, but that is outside this evidence.

### Gaps
- I found no benchmark of animal vocalizer identity among same-species individuals in video, and no AVISeg per-category score for "dog".
- I could not retrieve "Looking to Listen" same-gender SDR breakdowns.

## Q3. Do static-frame localizers degenerate to "find the dog" rather than "find the barking dog"? Evidence and fixes.

### Takeaway
Yes, strongly. Vision-only models with no audio beat every self-supervised AV localizer on VGG-SS. Saliency maps light up on objects that cannot make sound. On a same-category multi-entity benchmark, static localizers score around 6–7% CIoU. The fixes with evidence are temporal or motion modeling (about 2x gain on AVATAR Multi-entity), same-image hard negatives (LVS), silent-object suppression and negative benchmarks, and spatial audio (not available here).

### Cited Findings
- On VGG-SS, a vision-only MiniGPT-v2 (no audio) reaches CIoU 48.88 / AUC 49.07, against the best AV model, FNAC, at 39.50 / 39.66. The authors write: "vision-only models without any audio information provided outperform existing models on both AVSL benchmarks". On Epic-Sounding-Object, a hand-object interaction detector scores 43.54 CIoU against EgoLoc's 38.71. — [arXiv 2409.06709](https://arxiv.org/html/2409.06709)
- "Do We Need Sound for Sound Source Localization?" (ACCV 2020) concludes that "visual information is dominant" on the adopted benchmark. Its saliency maps respond to sound-incapable objects such as a "china cabinet". — [arXiv 2007.05722](https://arxiv.org/html/2007.05722)
- Mo & Morgado (NeurIPS 2022) note that standard evaluation ignores whether a model correctly predicts the *absence* of a visible sound source, and that silent-object suppression can introduce false positives. — [NeurIPS 2022 paper](https://papers.neurips.cc/paper_files/paper/2022/file/f3f2ff9579ba6deeb89caa2fe1f0b99c-Paper-Conference.pdf)
- "Aligning Sight and Sound" (2024) builds a synthetic benchmark with silent objects and off-screen sounds, where the model should localize nothing. It notes failure when sounding objects are smaller than silent ones. — [arXiv 2407.13676](https://arxiv.org/pdf/2407.13676)
- AVATAR Multi-entity: static methods score CIoU 5.5–7.0, while TAVLO's temporal model reaches 12.08, and baselines "highlight non-sounding drums". — [arXiv 2507.04667](https://arxiv.org/html/2507.04667)
- Mix-and-Localize fails more with same-gender speakers. — [arXiv 2211.15058](https://arxiv.org/html/2211.15058)
- AVISM's audio fusion adds about 4.7 FSLA points over a no-audio video instance segmenter, so most of the score comes from visual tracking and segmentation. — [arXiv 2310.18709](https://arxiv.org/html/2310.18709)

### Inferences
- Any project evaluation must use **same-class hard negatives**: other dogs in the same frame at the same time. "Dog vs background" metrics would reproduce the benchmark bias. The project's synthetic composites already do this, and chance there is about 42%, so the existing 60–65% precision is a meaningful instance-level signal.
- Training a localizer on tiled single-dog mixtures should include tiles where the non-barking dogs are also moving (walking, panting) and where the barking dog is visually small or occluded. Otherwise the model can learn "moving dog = barking dog" or "biggest dog = barking dog". Shuffled-time negatives (the same dog's video, shifted audio) force true synchrony, by analogy with ASD and TAVLO.

### Gaps
- I found no study measuring the saliency shortcut specifically for animals or dogs.

## Q4. Does conditional separation (separate audio per visual dog, then check bark presence per stream) work for short impulsive vocalizations?

### Takeaway
There is no direct evidence for impulsive animal vocalizations. Visually guided separation is demonstrated mainly on sustained music and speech, using spectrogram masks over seconds-long windows and appearance features that are category-level. For same-class sources, separation relies on per-instance motion or lip sync, as in Sound of Motions and Looking to Listen. With a mono mic and same-breed dogs, the separator would have to learn exactly the motion-to-audio timing the project already exploits, so it is unlikely to beat a direct "is this track barking now" classifier.

### Cited Findings
- No paper retrieved studied transient or impulsive sounds for Sound of Pixels-style separation. The closest note: Move2Hear (an active AV separation system) "is unable to handle the time-varying and transient nature of audio", per the follow-up work. — [Active AV separation of dynamic sources, arXiv 2202.00850](https://arxiv.org/pdf/2202.00850)
- Co-separation-style methods "implicitly assume that videos contain single-source sounds". — [Weakly-supervised AV detection and separation, arXiv 2104.02606](https://arxiv.org/pdf/2104.02606)
- A 2025 generative AV separation paper notes that visually guided methods struggle on unconstrained video. Success is likelier with "a distinct sounding object, such as solo videos in MUSIC". SDR, SIR and SAR may misreport quality under pervasive noise. — [arXiv 2509.22063](https://arxiv.org/pdf/2509.22063)
- Same-instrument separation works only with motion cues: Sound of Pixels gets 1.7–3.6 dB SDR on same-instrument duets, against about 5–6.5 dB for Sound of Motions. — [arXiv 1904.05979](https://arxiv.org/pdf/1904.05979)
- Speech separation conditioned on one face works from mono mixtures and was trained on synthetic summed mixtures. — [arXiv 1804.03619](https://arxiv.org/abs/1804.03619)

### Inferences
- With two same-breed dogs barking alternately, a per-dog separator is effectively solving an attribution problem: assigning each pulse to a track. With overlapping barks, separation could in principle help, but barks are about 0.1–0.3 s broadband transients. Spectrogram-mask separators with STFT windows and 1–6 s contexts tend to smear these. This is unverified for barks.
- A cheaper path that matches the evidence: keep the existing bark-pulse detector for timing and run a learned per-track "vocalizing" classifier (ASD-style) conditioned on pulse timestamps. Use separation only as a later experiment.

### Gaps
- I found no published SDR or detection results for visually conditioned separation of barks or other short animal calls.

## Q5. Compute and data needed for a small team to train on synthetic multi-dog mixtures

### Takeaway
The published models in this space are small and trained on modest hardware. Expect ResNet-18-class encoders and 1–4 GPUs. AVISM trained on 2 Quadro 6000 GPUs for 48k iterations. Light-ASD and LR-ASD have about 1M parameters. Data volumes run from about 10k clips (TAVLO) to tens of thousands. A tiled-mixture dataset built from the project's single-dog clips is in this range, but the main risk is domain gap and shortcut learning, not compute.

### Cited Findings
- Sound of Pixels' official code lists "1–4 GPUs". — [GitHub](https://github.com/hangzhaomit/sound-of-pixels)
- Mix-and-Localize uses ResNet-18 audio and image encoders, batch size 128 and Adam at 1e-4. The paper does not state GPU count. — [arXiv 2211.15058](https://arxiv.org/html/2211.15058)
- TAVLO trains a ResNet-18 on a 10k-video VGGSound subset and still beats static baselines trained on 144k clips on Multi-entity. — [arXiv 2507.04667](https://arxiv.org/html/2507.04667)
- AVISM was trained on 2 Quadro 6000 GPUs, batch size 1, for 48k iterations. AVISeg has 616 training videos. — [arXiv 2310.18709](https://arxiv.org/html/2310.18709)
- Light-ASD has about 1.0M params and 0.6G FLOPs; LR-ASD has 0.84M params; LoCoNet has 34.3M params and 0.51G FLOPs. — [Light-ASD](https://arxiv.org/pdf/2303.04439); [LoCoNet](https://arxiv.org/html/2301.08237v2)
- Co-Separation needs an object detector (about 30k images, 15 classes) plus training mixtures of at most two categories. Its example command uses 8 GPUs, but that is not a reported requirement. — [GitHub](https://github.com/rhgao/co-separation)
- "Looking to Listen" built its training set from synthetic mixtures of clean speech videos. — [arXiv 1804.03619](https://arxiv.org/abs/1804.03619)

### Inferences
- A practical recipe is a dog-ASD model. Per-track crop sequences of about 0.5–1 s around each detected pulse are encoded by a small 2D+temporal CNN or a pose-keypoint stream. Audio around the pulse is encoded by a small CNN. Training is a binary or contrastive loss, with positives from the true barking dog and negatives from other same-frame dogs and time-shifted audio. This fits on a single consumer GPU (estimate, not from a source).
- Synthetic tiling caveats: tiles create separate visual contexts and lighting, and the mixed audio lacks room acoustics shared across dogs. Add real multi-dog clips for validation only. Also randomize tile size and position so the model cannot exploit tile boundaries.

### Gaps
- No source gives GPU-hours for any AV localization or separation model in this survey. I found no paper that trains on synthetic tiles of animals.
