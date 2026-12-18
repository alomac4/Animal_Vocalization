# Phone video spatial audio (stereo / multi-mic DOA) as a cue for "which dog is barking"

Research date: 2026-11-23. Scope: what spatial information consumer phone video audio contains, which methods extract it, achievable accuracy, and constraints for an Expo/React Native (Android) app with a Python server. Items labelled "Inference" are my reasoning or arithmetic, not sourced claims.

## Q1. Do phones record true stereo / spatial audio in video by default, and how processed is it?

### Takeaway
Recent iPhones (XS/XR/11 and later) and most mid/high-end Android phones record two-channel video audio built from several built-in mics, and the stereo image follows device orientation. The channels are usually processed (beamformed, mixed, noise-reduced), not raw mic signals. Since iOS 18, iPhone 16 Pro and later can also record first-order Ambisonics (FOA). Third-party capture paths, external mics and messaging/social re-encoding often reduce the audio to mono or dual-mono, so check every file.

### Cited Findings
- iOS 14 added stereo recording from built-in mics on supported hardware via AVAudioSession, using a stereo polar pattern plus an input orientation. To make stereo, the device "records from all the device microphones simultaneously". For video, the input orientation should be set before recording and stay fixed for the whole recording. — [Apple WWDC20 session 10226](https://developer.apple.com/wwdc20/10226); [orientation part](https://developer.apple.com/videos/play/wwdc2020/10226?time=417)
- An Apple forum reply lists iPhone XS, XS Max, XR and the iPhone 11 series as supporting built-in stereo capture, and tells apps to check `supportedPolarPatterns` at runtime instead of relying on a device list. — [Apple Developer Forums 652770](https://developer.apple.com/forums/thread/652770)
- Users report that the iPhone XS recorded stereo only in video, before iOS 14 opened it to audio apps. — [AppleVis forum](https://applevis.com/forum/ios-ipados/iphone-xs-stereo-recording)
- iPhone spatial audio: stored as first-order Ambisonics (an omni channel plus front-back, left-right and up-down dipoles). The capture API arrived in iOS 18: `AVCaptureDeviceInput.multichannelAudioMode = .firstOrderAmbisonics` with AVCaptureMovieFileOutput. iOS 26 adds AVAssetWriter support. Files carry a stereo AAC track for compatibility, a spatial track in APAC (Apple Positional Audio Codec) and a metadata track for the "Audio Mix" effect. — [Apple WWDC25 session 251](https://developer.apple.com/videos/play/wwdc2025/251/)
- Apple's sample code needs a device that supports spatial audio capture, "like an iPhone 16 Pro or later". — [Apple: Capturing Spatial Audio in your iOS app](https://developer.apple.com/documentation/avfoundation/capturing-spatial-audio-in-your-ios-app)
- APAC supports scene-based content up to third-order Ambisonics. — [Apple APAC PDF](https://developer.apple.com/av-foundation/Apple-Positional-Audio-Codec.pdf)
- Developers say public documentation on APAC and the spatial audio format is thin. — [Apple Developer Forums 801541](https://developer.apple.com/forums/thread/801541)
- Third-party iOS capture can come out mono. One developer found that audio written with AVCaptureAudioDataOutput and AVAssetWriter was mono, while the stock Camera app's audio was stereo. — [Apple Developer Forums 749527](https://developer.apple.com/forums/thread/749527)
- Another developer found that writing .m4a gave dual mono and switching to .wav gave true stereo, so the container/encoder path can collapse stereo. — [Apple Developer Forums 758619](https://developer.apple.com/forums/thread/758619)
- With external mics, iPhones often record mono even from a stereo microphone. — [Apple Community 253640850](https://discussions.apple.com/thread/253640850); [Apple Community 255969347](https://discussions.apple.com/thread/255969347)
- Orientation: phones generally assign channels to mics according to device orientation. The OnePlus 5 (2017) had a bug that inverted left/right in one of the two landscape orientations. — [9to5Google 2017](https://9to5google.com/2017/07/01/oneplus-5-inverted-audio-recording-channels/)
- An ASUS user reports inverted stereo in video recording. A Fairphone 6 camera app records audio only on the left channel. — [ASUS Zentalk](https://zentalk.asus.com/en/discussion/comment/173241); [/e/ OS GitLab issue 9227](https://gitlab.e.foundation/e/backlog/-/work_items/9227)
- An iOS app ("Flip Stereo") exists to fix reversed stereo in selfie-mode videos. — [App Store](https://apps.apple.com/app/id6751004078)
- Audio zoom (Samsung "Zoom-In Mic" since Galaxy Note 10 in 2019, Pixel 5 audio zoom, iPhone 11, Galaxy S20, Motorola Edge+) is beamforming toward the zoomed region. More mics and wider spacing give more room to steer. — [DXOMARK: What is Audio Zoom](https://www.dxomark.com/what-is-audio-zoom-for-smartphones/); [9to5Google Pixel 5](https://9to5google.com/2020/10/01/pixel-5-audio-zoom-hands-on-video/); [Samsung support](https://www.samsung.com/us/support/answer/ANS10003428/)
- PhoneArena argues that audio zoom partly "fakes" focus by raising gain. One teardown-style comparison found the Note 10+ used only the mic near the rear camera for zoom-in mic. — [PhoneArena](https://www.phonearena.com/news/Impressive-tech-damaging-results---dont-use-this-camera-feature-unless-intended_id178385); [Wccftech](https://wccftech.com/iphone-11-vs-galaxy-note-10-plus-note-10-lose/amp/)
- Android Q (10) added the MicrophoneDirection API so apps can ask the mics to focus in a direction. — [Android Authority](https://www.androidauthority.com/android-q-microphones-973101/)
- Some hardware delivers a duplicated mono channel rather than "true stereo" (two different signals). — [Addpipe blog](https://blog.addpipe.com/recording-true-stereo-audio-using-getusermedia/)
- Re-encoding by messaging and social apps:
  - Instagram engineering confirms AAC delivery (64 kbps before an upgrade) but says nothing about channel layout. — [Instagram Engineering](https://instagram-engineering.com/improving-instagrams-music-audio-quality-284e555102e9)
  - Users report Instagram uploads "summed to MONO" while Twitter and Facebook keep stereo (anecdotal). — [Gearspace](https://gearspace.com/threads/audio-on-instagram.1130089/)
  - The Telegram iOS app streams stereo videos with identical L/R channels. — [Telegram bug tracker](https://bugs.telegram.org/c/66408/3)
  - A WhatsApp no-audio case was really a phase-inverted stereo channel cancelling in a mono downmix. That suggests a downmix on some path but does not prove WhatsApp downmixes. — [Adobe community](https://community.adobe.com/t5/premiere-pro-discussions/video-not-playing-audio-on-certain-phones/td-p/13778775)

### Inferences
- In landscape video, the phone's widely spaced mics (typically one at the bottom edge and one near the top/earpiece or camera, roughly 12–16 cm apart) form the left-right pair. In portrait, the left-right baseline is only the phone's width or the spacing between mics on the top edge, around 1–7 cm, and some phones may effectively output near-mono. So landscape clips should carry much stronger inter-channel time cues than portrait clips. This is consistent with the orientation-dependent mapping above, but I found no per-model mic-coordinate tables.
- Stock camera stereo is a processed render: Apple says it uses "all microphones", and Android HALs mark channels as PROCESSED (see Q4). Inter-channel level difference (ILD) and phase may come from a beamformer rather than a physical spacing, so the delay-to-angle mapping is unknown and differs per device. Calibrating per device, or learning the mapping from the video tracks (self-supervised, as Gan et al. did), is safer than using geometric formulas.
- AAC at low bitrates can use joint-stereo tools (M/S and especially intensity stereo) that keep level cues but remove inter-channel phase/time cues above some frequency. Social or messaging re-encodes may therefore keep "stereo" channels whose TDOA is unusable. I found no source documenting the exact encoder settings WhatsApp or Instagram use.
- iPhone FOA (iPhone 16 Pro+, iOS 18+) is the richest consumer format (full azimuth without front/back ambiguity). But the stock Camera app's spatial capture and APAC decoding outside Apple platforms are hard to use from a Python server. The file's AAC stereo compatibility track is the practical input.

### Gaps
- No authoritative per-model tables of mic count and coordinates for current Pixel/Samsung phones. Teardowns exist but I did not find a consolidated source.
- No official documentation of whether WhatsApp, Instagram or TikTok downmix to mono or use intensity stereo. Only anecdotes.
- Whether the iOS "Record Stereo" setting toggle (in Settings > Camera on recent iOS) affects third-party apps was not confirmed.
- Samsung's "360 Audio" recording and Pixel "Audio Magic Eraser"/"Speech enhancement" effects on stored channels: not researched in depth.

## Q2. DOA methods with 2 mics 1–15 cm apart: accuracy, ambiguity, reverberation, impulsive sources

### Takeaway
GCC-PHAT time difference of arrival (TDOA) on the two channels is the standard tool. With a ~15 cm landscape baseline at 48 kHz, one sample of delay is about 2.7° near broadside, and sub-sample interpolation improves on that. At ~2 cm spacing, one sample is about 20°, which is too coarse for nearby dogs. Reverberation and low SNR are the main error sources. Short impulsive barks help GCC-PHAT because the onset is broadband and arrives before the reflections. A two-mic pair has only cone-of-confusion (front/back) ambiguity, and restricting candidates to the camera field of view removes it.

### Cited Findings
- GCC-PHAT gives a TDOA τ. DOA θ = arccos(τ·c/d) with c = 343 m/s and d the mic spacing. Discretization error comes from rounding the TDOA to an integer sample. — [Grondin & Glass, arXiv 1811.11787](https://ar5iv.labs.arxiv.org/html/1811.11787)
- In that study (two mics 5 cm apart, 16 kHz, max TDOA about 2.3 samples), close mics at a low sample rate are called "challenging". Accuracy falls as reverberation (reflection coefficients 0 / 0.3 / 0.6) rises and as SNR drops (10–40 dB tested). Interpolation (FFT×2 plus quadratic interpolation, or SVD) recovers most of the accuracy of exact computation. — [Grondin & Glass](https://ar5iv.labs.arxiv.org/html/1811.11787)
- GCC peaks can point to reflections in reverberant conditions. Estimates are unstable in high reverberation and low SNR. PHAT weighting improves robustness. — [search summary of EUSIPCO 2009 and related papers](https://new.eurasip.org/Proceedings/Eusipco/Eusipco2009/contents/papers/1569192234.pdf) (secondary; treat as general background)
- Audio zoom and beamforming quality improves with more mics and wider spacing. — [DXOMARK](https://www.dxomark.com/what-is-audio-zoom-for-smartphones/)

### Inferences (arithmetic, c = 343 m/s, fs = 48 kHz)
- Maximum TDOA = d/c: 15 cm gives 437 µs (about 21 samples); 5 cm gives 146 µs (about 7 samples); 2 cm gives 58 µs (about 2.8 samples).
- Angular step per sample near broadside, Δθ ≈ c/(fs·d·cos θ): about 2.7° at 15 cm, 8.2° at 5 cm, 20° at 2 cm. Resolution gets worse toward endfire (|θ| → 90°), so it is best near the image centre if the baseline is perpendicular to the optical axis.
- Typical phone main-camera horizontal FOV is about 65–80°. Two dogs a quarter-frame apart are about 15–20° apart in azimuth. With a 15 cm landscape baseline and sub-sample GCC-PHAT, that separation is resolvable in benign rooms. With a portrait baseline of a few cm it usually is not.
- Spatial aliasing (phase wrap) starts above f = c/(2d): about 1.1 kHz at 15 cm and 3.4 kHz at 5 cm. Phase-difference methods per frequency bin become ambiguous above that. GCC-PHAT over a broadband bark (energy ~0.5–4+ kHz) still gives a single dominant peak, but harmonic, tonal howls/whines may produce side peaks. Restrict the lag search to the physically possible ±d/c window and weight by bark-onset frames.
- ILD between phone mics is mostly a diffraction/shadowing effect from the phone body plus the beamformer. It is small and frequency-dependent for sources more than ~1 m away. It is weaker than ITD/TDOA but survives intensity-stereo coding, so it is a fallback cue.
- Short pulses (50–300 ms): use the first ~5–20 ms after each onset (the precedence-effect idea), when the direct path dominates before reverberation builds up. Indoors with hard walls, expect reflection-induced outliers. Use per-pulse confidence (GCC peak-to-sidelobe ratio) and abstain when it is low.
- The audio-to-video time offset (A/V sync, often tens of ms) does not affect TDOA, because both channels share a clock. Mapping TDOA to image x does require knowing the baseline orientation and whether channels are swapped (selfie mode or 180° landscape).
- Near-field: dogs 1–5 m away with d ≤ 15 cm are effectively far-field, so the plane-wave formula holds.

### Gaps
- I found no published measured DOA error for stock smartphone stereo video in real rooms, nor any for animal vocalizations. Numbers above are geometric bounds, not measured performance.
- How much of the inter-channel delay survives the vendor processing chain (beamforming/AGC/NR) is undocumented.

## Q3. Prior work on audio-visual localization / diarization with stereo or multi-mic video, and gains over mono

### Takeaway
Stereo or multi-channel audio consistently beats mono for localizing sound sources in video. The clearest stereo result (Gan et al., ICCV 2019) gives about +19 AP@0.5 over the same model with mono. Multi-mic arrays (16 channels, AR glasses) give much larger gains, but those rigs are far better than a phone's processed stereo.

### Cited Findings
- **Gan et al., "Self-Supervised Moving Vehicle Tracking with Stereo Sound", ICCV 2019:**
  - Setup: a visual detector teaches a stereo-audio network, which then localizes vehicles from stereo audio plus camera metadata alone. Recording used a smartphone plus an external Shure MV88 stereo condenser mic, not the phone's own mics. The dataset has 3,243 clips (about 3 h) from 15 streets.
  - Table 1: stereo model AP@0.5 = 57.47 vs a mono baseline (channels summed) of 38.57. AP@Ave is 21.55 vs 11.80; with tracking, AP@0.5 is 60.70. The visual YOLOv2 oracle reaches 79.54. Multi-vehicle scenes are harder.
  - Sources: [arXiv 1910.11760](https://arxiv.org/abs/1910.11760); [CVF open access](https://openaccess.thecvf.com/content_ICCV_2019/html/Gan_Self-Supervised_Moving_Vehicle_Tracking_With_Stereo_Sound_ICCV_2019_paper.html)
- **Berghi & Jackson, "Audio-visual talker localization in video for spatial sound reproduction" (2024):**
  - Setup: 16-mic array (450 mm aperture) on the Tragic Talkers dataset.
  - Results: mono audio-only gives azimuth error 4.7° and F1 30.0. Single-channel AV methods (ASC/TalkNet) give 1.1°/0.79° and F1 67.6/84.9. A multichannel audio-only CRNN gives 0.88° and F1 90.9. Multichannel AV gives 0.72° and F1 94.9.
  - They note that mono-audio active speaker detection (ASD) "is detected only when visible" because mono lacks spatial cues.
  - Source: [arXiv 2406.00495](https://arxiv.org/html/2406.00495v1)
- Berghi et al. also report binaural-feature egocentric ASD/localization improving over baselines on EgoCom and EasyCom. — [arXiv 2312.14021](https://arxiv.org/html/2312.14021v1)
- Learning spatial features from audio-visual correspondence (self-supervised, multichannel). — [arXiv 2307.04760](https://arxiv.org/html/2307.04760v4)
- EasyCom (Meta, 2021): about 5–6 h of AR-glasses egocentric video with a multi-channel mic array and speaker pose. — [arXiv 2107.04174](https://ar5iv.labs.arxiv.org/html/2107.04174)
- Jiang, Murdock & Ithapu (CVPR 2022) fuse video with 4 fixed mics for 360° active speaker localization, with "significantly improved" results vs prior AV ASL/ASD on EasyCom. — [CVPR 2022 paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Jiang_Egocentric_Deep_Multi-Channel_Audio-Visual_Active_Speaker_Localization_CVPR_2022_paper.pdf)
- Zhao et al. (2023) audio-visual speaker localization from egocentric views at 2° resolution, tested on EasyCom. — [arXiv 2309.16308](https://arxiv.org/pdf/2309.16308)
- MuST spherical world-locking (2024) notes EasyCom labels are phrase-level and coarse. — [arXiv 2408.05364](https://arxiv.org/pdf/2408.05364)

### Inferences
- The Gan et al. recipe maps directly onto this project. Visual dog tracks (teacher) can supervise a stereo-audio student that predicts the barking dog's image x-position from stereo spectrograms or GCC features, with no manual labels needed. The caveat is that their stereo came from a dedicated X/Y stereo mic, which is cleaner than phone-internal processed stereo.
- Published gains from many-mic arrays (16-mic, AR glasses) should not be extrapolated to phone stereo. Expect a modest, data-dependent cue that is useful for breaking ties between dogs separated horizontally, not for dogs at similar azimuth or with one occluding the other.

### Gaps
- I found no published work on animal-vocalizer attribution using phone stereo, and no study quantifying smartphone-internal stereo vs mono for AV speaker localization.
- Exact numbers for Berghi's binaural egocentric paper and for Jiang et al. vs mono baselines were not extracted.

## Q4. Can an Android app (and Expo/RN) access raw multi-mic audio during video capture?

### Takeaway
Android's APIs can request 2+ channels and report which physical mics feed each channel, but whether channels are raw or processed is up to the device HAL. UNPROCESSED needs a privileged permission per the docs found. The common RN/Expo camera libraries expose no channel controls, so true stereo capture almost certainly needs a custom native module (CameraX `Recorder` audio settings, or a parallel `AudioRecord` with `CAMCORDER` source and a stereo or channel-index mask). The cheaper first step is to measure what the stock camera app or the current library already writes.

### Cited Findings
- `MediaRecorder.AudioSource.CAMCORDER` is a "microphone audio source tuned for video recording, with the same orientation as the camera if available" (API 7). `UNPROCESSED` (API 24) is "tuned for unprocessed (raw) sound if available, behaves like DEFAULT otherwise". In the version surfaced by search it requires CAPTURE_AUDIO_OUTPUT. — [Android MediaRecorder.AudioSource](https://developer.android.com/reference/android/media/MediaRecorder.AudioSource)
- Devices that support unprocessed capture must report it via `AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED`. — [Android CDD 5.11](https://android.googlesource.com/platform/compatibility/cdd/+/refs/tags/android-9.0.0_r9/5_multimedia/5_11_unprocessed-audio.md)
- The Android CDD audio-recording section lists stereo, 48 kHz, 16-bit PCM capture formats. — [Android CDD 5.4](https://android.googlesource.com/platform/compatibility/cdd/+show/refs/tags/android-platform-12.1.0_r10/5_multimedia/5_4_audio-recording.md)
- `AudioFormat`: channel index masks (API 23) select endpoint channels by number, and "Multichannel AudioRecord sessions should use channel index masks". The canonical mask is `(1 << channelCount) - 1`. `CHANNEL_IN_STEREO` = 0xC. — [Android AudioFormat](https://developer.android.com/reference/android/media/AudioFormat)
- AOSP: an index mask takes priority over a position mask in AudioRecord. — [android_media_AudioRecord.cpp](https://android.googlesource.com/platform/frameworks/base/+/master/core/jni/android_media_AudioRecord.cpp)
- `AudioRecord.getActiveMicrophones()` returns `MicrophoneInfo` objects (API 28):
  - `getPosition()` gives the mic location in metres, or POSITION_UNKNOWN.
  - `getChannelMapping()` gives, for each channel, CHANNEL_MAPPING_DIRECT (raw from that mic) or CHANNEL_MAPPING_PROCESSED (mixed from this and possibly other mics).
  - Source: [Android MicrophoneInfo](https://developer.android.com/reference/android/media/MicrophoneInfo)
- Android BLE-audio guidance says to check for stereo input by testing whether the device reports two or more channels and to fall back to mono. — [Android BLE audio recording](https://developer.android.com/develop/connectivity/bluetooth/ble-audio/audio-recording)
- An Android voice-recorder issue reports that the default source produced only one channel. — [Simple Voice Recorder issue 187](https://www.github.com/SimpleMobileTools/Simple-Voice-Recorder/issues/187)
- A CameraX developers thread asks whether the audio stream can be separated and processed during video capture. This points to limited audio control in CameraX's `Recorder`. — [CameraX group](https://groups.google.com/a/android.com/g/camerax-developers/c/WK7sGM4cQ0U)
- Recent CameraX threads (2026) report audio sync problems in 1.6.0-rc01 / 1.7.0-alpha01. — [CameraX group](https://groups.google.com/a/android.com/g/camerax-developers/c/jTU_jpHSHrE)
- iOS side: an app must set a stereo polar pattern and orientation on AVAudioSession, or record FOA via `multichannelAudioMode`. Otherwise third-party capture may be mono. — [WWDC20 10226](https://developer.apple.com/wwdc20/10226); [WWDC25 251](https://developer.apple.com/videos/play/wwdc2025/251/); [Apple forum 749527](https://developer.apple.com/forums/thread/749527)

### Inferences
- `MicrophoneInfo.getChannelMapping()` plus `getPosition()` is the on-device way to learn, per phone, whether the two recorded channels are DIRECT from two physically separated mics and how far apart they are. Logging this alongside each upload would let the server choose a geometric DOA model or skip the cue.
- Many phones probably accept `CHANNEL_IN_STEREO` with `CAMCORDER` and return processed stereo. Raw per-mic channels via `UNPROCESSED` are not universally available. This is an inference from the API docs, not a device survey.
- Expo and React Native: I found no documented channel setting in `expo-camera` (`recordAsync`) or react-native-vision-camera. Both wrap CameraX on Android (and AVFoundation on iOS), so assume the default and verify the channel count with ffprobe on real outputs. Options:
  1. Import videos recorded by the stock camera app, which is the most likely route to orientation-aware stereo.
  2. Write a small native module that runs a parallel `AudioRecord` (CAMCORDER, stereo, 48 kHz) during capture and uploads the WAV next to the video. Clock alignment is needed, but TDOA lives within the WAV, so A/V alignment only needs to be at bark-segment level.
  3. On iOS, configure stereo polar pattern and orientation in a native module.

### Gaps
- I could not fetch VisionCamera's Android RecordingSession source (the URL returned 404) or expo-camera's audio config, so their channel count is unverified.
- No public survey of which Android devices return DIRECT vs PROCESSED channels or support UNPROCESSED.
- The exact CameraX `AudioSpec` channel API was not verified from docs.

## Q5. Is stereo DOA worth adding, and how can we quickly check whether a video has usable stereo?

### Takeaway
It is worth adding as an opt-in, confidence-gated secondary cue, not a primary attribution method. It should only vote when (a) the file has two genuinely different channels, (b) the clip is landscape with a wide baseline, and (c) GCC-PHAT gives a sharp peak on bark onsets that falls within the camera FOV mapping. Expect it to help separate horizontally separated dogs and to abstain often (portrait clips, messaging re-encodes, reverberant rooms). The quick check takes a few lines of ffprobe/numpy.

### Cited Findings
- Stereo vs mono gain in the closest analogous published setup: AP@0.5 57.5 vs 38.6. — [Gan et al. ICCV 2019](https://arxiv.org/abs/1910.11760)
- Dual-mono files and one-sided channels are common failure modes. — [Apple forum 758619](https://developer.apple.com/forums/thread/758619); [Fairphone issue](https://gitlab.e.foundation/e/backlog/-/work_items/9227); [Addpipe](https://blog.addpipe.com/recording-true-stereo-audio-using-getusermedia/)
- Channel swaps happen with orientation or selfie mode. — [9to5Google](https://9to5google.com/2017/07/01/oneplus-5-inverted-audio-recording-channels/); [Flip Stereo](https://apps.apple.com/app/id6751004078)

### Inferences: quick usability check (server-side, per file)
1. `ffprobe -show_streams` and require `channels >= 2`. Note the codec, bit rate and the presence of extra tracks (an iPhone spatial file has an APAC track besides the AAC stereo track). Read the rotation/displaymatrix side data to know portrait vs landscape and whether it is front or back camera (front-camera clips may be mirrored or swapped).
2. Decode to float PCM at the native rate. Compute L−R energy relative to L+R energy. Below about −40 dB means dual mono, so mark the file unusable. Also check L/R RMS imbalance, since a one-sided channel indicates a broken file.
3. Inter-channel coherence and GCC-PHAT over the whole clip and per bark segment:
   - Collect the lag of the peak, the peak sharpness (peak-to-sidelobe ratio) and its spread across bark onsets.
   - Usable stereo shows non-zero, consistent lags within ±d/c (about ±21 samples at 48 kHz for 15 cm) that differ between barks from differently positioned dogs.
   - Lags pinned at 0 with high coherence suggest a processed or near-mono render.
   - Lags beyond any physical baseline suggest a synthetic or processed image, so trust only the sign or ordering.
4. Self-calibrate per clip. When only one dog is visible or vocal-mouth cues are confident, regress bark TDOA against the tracked dog's image azimuth (from intrinsics). This learns slope, offset and sign (fixing channel swaps) without device mic tables. Then use the fitted mapping for ambiguous multi-dog barks. If the fit is poor (low R²), disable the cue for that clip.
5. Fuse as a likelihood: for each candidate dog box, compute p(TDOA | dog azimuth) with a variance estimated from the calibration residuals. Multiply it into the existing attribution score, keeping the unknown/abstain option. Never treat it as identity, only as "which visible position".

### Gaps
- No ground-truth evaluation exists yet on this project's own dog videos. The real decision needs a small labelled set of multi-dog landscape clips: measure attribution accuracy with and without the stereo cue, broken out by phone model, orientation and upload path (direct vs WhatsApp/Instagram).
- iPhone FOA (APAC) decoding on a Linux/Python server was not investigated. FFmpeg APAC support status is unknown.
