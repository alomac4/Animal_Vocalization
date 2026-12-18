# Local measurements on the project's own videos (November 23, 2026)

These were measured in this session, not taken from literature.

## Current method results (synthetic composites built from single-dog clips)
- Old interval matcher (mouth landmarks + voice signature + breed): 0–10% coverage, 25% correct.
- Opt-in pulse-locked box motion (`pulse_motion`): 25–31% of bark pulses attributed, 60–65% correct
  end to end; 75–84% correct when dogs take turns; chance about 42%. The true dog is tracked at the
  pulse for only 71–76% of pulses (ceiling).
- Per-pulse cue ranking on set A (true dog top among tracked): box motion z 60–61%, DogFLW lip
  separation 55–58%, mouth-region motion 61%, motion/audio-envelope correlation 51%, matched motion
  62–65%. Leave-one-video-out logistic regression over all cues did not beat the simple rule.
- Voice signature (breed-audio embedding) same-dog pair AUC 0.74.

## Loudness vs Apple Depth Pro distance (248 pulses, 12 real single-dog scenes)
- Correlation of within-dog loudness with −20·log10(depth): 0.12. Robust loudness spread 2.2 dB;
  after 1/r correction 2.6 dB (worse). Scenes with >2× distance change: near half only 0.4–0.9 dB
  louder (1/r predicts 6–8 dB). Conclusion: distance-from-loudness is not usable in these clips.
  Note: per-dog loudness is fairly stable (2.2 dB robust), so loudness might still work as a
  same-video per-dog trait — untested.

## Stereo in the user's real multi-dog videos (GCC-PHAT at 60 loudest onsets, 48 kHz, |lag| ≤ 1 ms)
| Video | Channels | Side/mid energy | L/R corr | Share of onsets at zero lag | Lag spread |
|---|---|---|---|---|---|
| pack.mp4 (YouTube-sourced) | 2 | −4.0 dB | 0.44 | 42% | −3 … +22 samples, low peak sharpness |
| Dogs playing (phone/messaging file) | 2 | −10.8 dB | 0.86 | 92% | 0 … +3 |
| few dogs (YouTube-sourced, 1440p60) | 2 | −14.0 dB | 0.93 | 87% | −1 … +4 |

Two of three files are nominally stereo but carry almost no inter-channel delay at bark onsets —
no usable direction cue. pack.mp4 shows varied delays, possibly real spatial information or
post-production; unverified. Stereo DOA can only be a per-file, gated, optional cue.
