"""Dense bark counting research package: shared constants (no heavy imports).

Owner's design: count dense dog barks separately by finding isolated single
DogSpeak barks, measuring their START->PEAK (rise) and PEAK->END (fall) times,
synthesizing dense bouts with exact labels, and training a small model that
outputs a bark-PEAK and a bark-ACTIVITY probability every 10 ms frame.

Modules
-------
``envelope``  band-limited (300-6000 Hz) dB envelope, mono/16 kHz conversion,
              dependency-free WAV reading.
``isolate``   automatic isolated-single-bark finder and rise/fall statistics.
``synth``     synthetic dense-bout mixtures with exact labels and frame targets.
``model``     the small torch PEAK/ACTIVITY network (the only torch module).
``decode``    peak picking, start/end estimation and a no-training rule baseline.
``metrics``   optimal event matching, event/count metrics, Audacity label reading.

Shared framing: frame ``i`` is centred at ``i * HOP / SAMPLE_RATE`` seconds; a
waveform of ``n`` samples has ``1 + n // HOP`` frames (numpy code zero-pads
``N_FFT // 2`` samples on both sides, equal to ``torch.stft(center=True,
pad_mode='constant')``).  Times are float seconds from the start of the given
waveform.

Importing this package (and ``envelope``, ``isolate``, ``decode``, ``metrics``)
needs only numpy and the standard library; scipy/soundfile are never required at
import time.

Caveats (apply to every output of this package):

* Labels are AUTOMATIC: they come from DogSpeak barks that an envelope rule
  judged isolated, not from human annotation, and can be wrong.
* DogSpeak (Lekhak et al., 2025) is CC BY-NC-SA 4.0 noncommercial research
  data; statistics, caches and models derived from it inherit that restriction.
* Scores on synthetic mixtures are NOT real-world accuracy; real-world claims
  need the owner's labelled recordings.
* A bark count never identifies which dog barked (no individual vocalizer
  identity, and breed compatibility is not identity).
"""

SAMPLE_RATE = 16000
HOP = 160                      # 10 ms at 16 kHz
N_FFT = 512                    # 32 ms analysis window
N_MELS = 64
MEL_FMIN = 50.0
MEL_FMAX = 8000.0
BAND_HZ = (300.0, 6000.0)      # bark energy band used by the envelope rules
FRAME_SECONDS = 0.01           # == HOP / SAMPLE_RATE

__all__ = [
    'SAMPLE_RATE',
    'HOP',
    'N_FFT',
    'N_MELS',
    'MEL_FMIN',
    'MEL_FMAX',
    'BAND_HZ',
    'FRAME_SECONDS',
]
