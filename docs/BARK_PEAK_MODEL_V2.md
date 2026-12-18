# Bark peak counter v2 — real non-bark negatives and real evaluation

November 23, 2026. Research model only; not connected to the app. Goal: count barks,
including dense bouts, without firing on other sounds (bark duration need not be exact).

## Result

Real-world test: 157 AudioSet evaluation clips (10 s YouTube audio) with 539 human-labelled
barks (strong labels, Hershey et al. 2021), used once per model. A peak matches one labelled
bark interval (±0.1 s); peaks on other labelled dog/animal sounds are ignored; all other peaks
are false alarms. False alarms per minute are measured on 6.2 h of held-out non-bark audio
(AudioSet clips without dog labels, ESC-50 fold 5, LibriSpeech and MUSAN test splits).

| Model | F1 | Precision | Recall | Count error / 10 s clip | Exact count | ±1 | False peaks / min on non-bark audio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule baseline (no training) | 0.37 | 0.24 | 0.82 | 9.1 | — | — | — |
| v1 (DogSpeak + coloured noise) | 0.23 | 0.13 | 0.99 | 22.3 | 6% | 8% | 194 |
| v2a (+ ESC-50, LibriSpeech) | 0.45 | 0.30 | 0.94 | 7.4 | 16% | 23% | 38 |
| **v2b (+ MUSAN, AudioSet, harder mixes)** | **0.62** | **0.53** | 0.74 | **2.6** | **27%** | **56%** | **5.1** |

Dense real clips (6+ labelled barks, 8.0 on average, 33 clips): v2b count error 3.0 per clip,
bias +0.27 (v1: 18.2; rule: 6.4). v2b false peaks per minute by source: AudioSet 6.6, ESC-50 5.2,
music 1.5, noise 0.6, speech 0.2–0.5.

Owner test video (157.7 s, no labels): v1 found 489 peaks (401 outside the 18 Cnn6 bark
intervals); v2b finds 90 (44 outside). Some outside peaks may be real barks that Cnn6 misses.
Labels to listen to: `../Animal_Vocalization_Approach2_data/bark_peaks/real_video_v2b/dogs_playing.predicted_labels.txt`.

Synthetic hard test (held-out dogs over held-out negatives): F1 0.46 → 0.76, count error
12.2 → 2.5. In the densest synthetic bouts (gaps under 0.2 s, ~13.6 barks per clip, up to three
overlapping dogs) v2b is conservative: recall 0.67, precision 0.91, about 3.6 barks undercounted
per clip.

## What changed

- `scripts/bark_peaks/synth.py`: optional hard negatives — bark-free mixtures
  (`negative_prob`), real background crops (`background_prob`) and unlabelled non-bark foreground
  sounds (`distractor_prob`, `distractors_per_mix`, levels −10..+10 dB relative to the barks).
  Defaults reproduce v1 exactly (tested).
- `scripts/bark_peaks/negatives.py` + `prepare-negatives`: one int16 16 kHz store with leak-free
  splits (ESC-50 by fold without the dog class; LibriSpeech by speaker; MUSAN by file with
  dog/animal-named noise excluded; AudioSet balanced-train → train/validation, eval → test only).
- `scripts/prepare_audioset_barks.py`: real bark clips with per-bark intervals (eval: 157 clips,
  539 barks; balanced-train: 73 clips, 198 barks) and 3,000 no-dog-label negatives. Generic
  "Dog", "Animal", "Domestic animals, pets", "Canidae", yip, bow-wow, howl, growl and whimper
  intervals are ignore regions.
- `scripts/train_bark_peaks.py`: `--negatives`, `--mix-overrides`, `--init-run` (fine-tune),
  `--real-val` (checkpoint and threshold chosen by real-validation F1), new `false-alarms` and
  `evaluate-intervals` subcommands, `evaluate --negatives/--mix-overrides/--results-name`.

Training: v2a fine-tuned v1 for 40 min (ESC-50 + LibriSpeech, 15% bark-free mixes, 60%
distractors). v2b fine-tuned v2a for 45 min on the full store with 30% bark-free mixes, 80%
distractors (1–6), denser bouts (gaps from 60 ms, up to 3 dogs), selected at epoch 25 on the
73 real balanced-train clips (F1 0.482). Decode: threshold 0.50, 60 ms minimum peak spacing,
no activity gate. Checkpoint `run_v2b/best.pt`, 271,250 parameters, SHA-256
`b371e6e5…d30294`.

## Data and licences (all outside Git)

| Data | Location | Licence |
|---|---|---|
| DogSpeak barks | `Animal_Vocalization_Approach2_data/dogspeak` | CC BY-NC-SA 4.0 |
| ESC-50 (pinned GitHub master zip, SHA-256 805afc61…) | `E:\Datasets\bark_negatives\esc50` | CC BY-NC 3.0 |
| LibriSpeech dev-clean (MD5 matches OpenSLR) | `E:\Datasets\bark_negatives\librispeech` | CC BY 4.0 |
| MUSAN (MD5 matches OpenSLR) | `E:\Datasets\bark_negatives\musan` | mixed CC |
| AudioSet HF mirror `agkphysics/AudioSet` @ 0c609e83, eval + bal_train (46 GB, hashes verified) | `E:\Datasets\audioset_hf` | labels CC BY 4.0; YouTube audio |

The resulting model inherits noncommercial restrictions (DogSpeak, ESC-50). A separate data venv
(`Animal_Vocalization_Approach2_data/.data-venv`: pyarrow 18.1.0, soundfile 0.12.1, numpy 2.1.3)
reads the parquet shards; no shared environment was modified.

## Limits

- AudioSet labels are human but imperfect (missed or merged barks; faint dogs in "no dog"
  clips). The 73-clip real validation set is small; the eval set was used only for the final
  comparison above.
- Two dogs barking within ~60 ms still count as one peak; dense multi-dog bouts are undercounted.
- Start/end remain peak − 58 ms / peak + 116 ms (DogSpeak medians), not measured boundaries.
- Next steps if wanted: owner-labelled real clips from the phone, an opt-in app integration that
  counts peaks inside detected bark regions, or more real dense training data.
