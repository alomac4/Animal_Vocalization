"""Band-limited dB envelope, mono/16 kHz conversion and dependency-free WAV reading.

RESEARCH CODE ONLY.  numpy + standard library at import time; nothing here
needs scipy or soundfile (soundfile is tried lazily only for non-PCM-WAV files).

Framing (shared with ``synth`` and ``model``): frame ``i`` is centred at
``i * hop / rate`` seconds and a waveform of ``n`` samples has ``1 + n // hop``
frames.  The waveform is zero-padded by ``n_fft // 2`` samples on both sides,
which equals ``torch.stft(center=True, pad_mode='constant')``.

``band_envelope_db`` reports the mean-square power of the band-limited signal
(periodic Hann window, Parseval-normalised so a sine of amplitude ``A`` inside
the band reads ``10 * log10(A**2 / 2)`` dB), optionally averaged over
``smooth_frames`` neighbouring frames in the POWER domain (zero power beyond
the ends), then converted with ``10 * log10(power + 1e-12)``.  The 3-frame box
average leaks a third of a loud frame's power (-4.8 dB) into each neighbour,
so ``isolate`` uses it to judge regions but measures bark timing on the
unsmoothed track (:func:`band_power`); the 32 ms window itself still smears
onsets of only a few milliseconds.

Resampling (:func:`resample_poly`) is a numpy port of scipy's default
polyphase design, so the same audio gives the same result with or without
scipy installed.

Caveats: labels built on this envelope are automatic (isolated DogSpeak barks
found by envelope rules), DogSpeak is CC BY-NC-SA 4.0 noncommercial research
data, synthetic scores are not real-world accuracy, and a bark count never
identifies which dog barked.
"""
from __future__ import annotations

import math
import wave as _wave
from pathlib import Path

import numpy as np

from scripts.bark_peaks import BAND_HZ, HOP, N_FFT, SAMPLE_RATE

__all__ = [
    'POWER_EPS',
    'FLOOR_PERCENTILE',
    'to_mono_16k',
    'resample_poly',
    'band_power',
    'smooth_power',
    'power_to_db',
    'band_envelope_db',
    'frame_times',
    'noise_floor_db',
    'read_audio',
]

POWER_EPS = 1e-12              # dB = 10 * log10(power + POWER_EPS); silence reads -120 dB
FLOOR_PERCENTILE = 10.0        # noise floor = this percentile of a clip's envelope
_FRAMES_PER_CHUNK = 2048       # bounds envelope memory for long recordings
_RESAMPLE_CHUNK = 1 << 18      # output samples per resampling block
_KAISER_BETA = 5.0             # scipy.signal.resample_poly default window


def _as_1d_float64(wave) -> np.ndarray:
    array = np.asarray(wave, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f'expected a 1-D mono waveform, got shape {array.shape}')
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError('waveform contains non-finite samples')
    return array


# ----------------------------------------------------------------------------
# Resampling (numpy port of scipy.signal.resample_poly's default design)
# ----------------------------------------------------------------------------

def _lowpass_taps(up: int, down: int) -> tuple[np.ndarray, int]:
    """Kaiser(5.0) windowed-sinc FIR, unit DC gain times ``up``, length 2*half+1.

    Same design as ``scipy.signal.resample_poly`` with its default window:
    cutoff ``1 / max(up, down)`` of Nyquist and ``half = 10 * max(up, down)``.
    """
    max_rate = max(up, down)
    half = 10 * max_rate
    numtaps = 2 * half + 1
    cutoff = 1.0 / max_rate
    m = np.arange(numtaps, dtype=np.float64) - half
    taps = cutoff * np.sinc(cutoff * m) * np.kaiser(numtaps, _KAISER_BETA)
    taps = taps / taps.sum() * up
    return taps, half


def resample_poly(x, up: int, down: int) -> np.ndarray:
    """Rational resampling by ``up / down`` (zero-padded edges), float64 output.

    Pure numpy, equal to ``scipy.signal.resample_poly(x, up, down)`` with its
    default Kaiser window up to float rounding, so results do not depend on
    whether scipy is installed.  Output length is ``ceil(len(x) * up / down)``.
    """
    up, down = int(up), int(down)
    if up < 1 or down < 1:
        raise ValueError('up and down must be positive integers')
    x = _as_1d_float64(x)
    g = math.gcd(up, down)
    up, down = up // g, down // g
    if up == 1 and down == 1:
        return x.copy()
    n_in = x.size
    n_out = -(-(n_in * up) // down)
    out = np.zeros(n_out, dtype=np.float64)
    if n_in == 0 or n_out == 0:
        return out
    taps, half = _lowpass_taps(up, down)
    # Output m is sum_n x[n] * taps[half + m*down - n*up] over |m*down - n*up| <= half.
    n_taps = (2 * half) // up + 1
    pad = half // up + 2
    x_pad = np.concatenate((np.zeros(pad), x, np.zeros(pad + n_taps)))
    taps_pad = np.concatenate((np.zeros(up), taps, np.zeros(up)))  # index k + half + up
    for begin in range(0, n_out, _RESAMPLE_CHUNK):
        m = np.arange(begin, min(n_out, begin + _RESAMPLE_CHUNK), dtype=np.int64)
        t = m * down
        n_lo = -((half - t) // up)            # ceil((t - half) / up)
        acc = np.zeros(m.size, dtype=np.float64)
        for j in range(n_taps):
            n = n_lo + j
            k = t - n * up                    # in (-half - up, half]
            index = np.clip(k + half + up, 0, taps_pad.size - 1)
            acc += x_pad[n + pad] * taps_pad[index]
        out[begin:begin + m.size] = acc
    return out


def to_mono_16k(audio, rate: int) -> np.ndarray:
    """float32 mono waveform at ``SAMPLE_RATE`` (16 kHz).

    ``audio`` is float audio (full scale +/-1; integers are NOT rescaled),
    1-D ``(n,)`` or 2-D ``(n, channels)`` (soundfile's ``always_2d`` layout);
    channels are averaged.  Other rates are converted with
    :func:`resample_poly` (numpy only).
    """
    rate = int(rate)
    if rate <= 0:
        raise ValueError(f'sample rate must be positive, got {rate}')
    array = np.asarray(audio)
    if array.ndim == 2:
        array = array.astype(np.float64).mean(axis=1) if array.shape[1] > 0 else np.zeros(array.shape[0])
    elif array.ndim != 1:
        raise ValueError(f'expected audio of shape (n,) or (n, channels), got {array.shape}')
    mono = _as_1d_float64(array)
    if rate != SAMPLE_RATE:
        mono = resample_poly(mono, SAMPLE_RATE, rate)
    return np.ascontiguousarray(mono, dtype=np.float32)


# ----------------------------------------------------------------------------
# Envelope
# ----------------------------------------------------------------------------

def frame_times(n_frames: int, hop: int = HOP, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Centre time (s) of each frame: ``i * hop / rate``, float64."""
    return np.arange(max(int(n_frames), 0), dtype=np.float64) * int(hop) / float(rate)


def band_power(wave, rate: int = SAMPLE_RATE, *, band_hz=BAND_HZ, n_fft: int = N_FFT,
               hop: int = HOP) -> np.ndarray:
    """Unsmoothed per-frame band power (linear, float64, length ``1 + len(wave) // hop``).

    Hann-windowed (periodic) ``n_fft``-point frames on the centred framing; the
    power of the rfft bins whose frequency lies in ``[band_hz[0], band_hz[1]]``
    is Parseval-normalised to the band-limited mean-square level.
    """
    x = _as_1d_float64(wave)
    rate, n_fft, hop = int(rate), int(n_fft), int(hop)
    if rate <= 0 or n_fft < 2 or hop < 1:
        raise ValueError('rate, n_fft and hop must be positive (n_fft >= 2)')
    lo_hz, hi_hz = float(band_hz[0]), float(band_hz[1])
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / rate)
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    if not band.any():
        raise ValueError(f'no FFT bin lies in band {band_hz} for rate={rate}, n_fft={n_fft}')

    n_frames = 1 + x.size // hop
    half = n_fft // 2
    padded = np.concatenate((np.zeros(half), x, np.zeros(n_fft)))
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)   # periodic Hann
    scale = 2.0 / (n_fft * float(np.sum(window * window)))
    power = np.empty(n_frames, dtype=np.float64)
    for first in range(0, n_frames, _FRAMES_PER_CHUNK):
        last = min(n_frames, first + _FRAMES_PER_CHUNK)
        index = (np.arange(first, last) * hop)[:, None] + np.arange(n_fft)[None, :]
        spectrum = np.fft.rfft(padded[index] * window[None, :], axis=1)[:, band]
        power[first:last] = scale * np.sum(spectrum.real ** 2 + spectrum.imag ** 2, axis=1)
    return power


def smooth_power(power, smooth_frames: int = 3) -> np.ndarray:
    """Centred moving average over ``smooth_frames`` (odd) frames of a power track.

    Frames beyond either end count as silence (zero power), matching the
    zero-padded waveform, so an edge never gains a spurious maximum.  0 or 1
    (or None) returns a copy unchanged.
    """
    power = np.asarray(power, dtype=np.float64).reshape(-1)
    smooth = 1 if smooth_frames is None else int(smooth_frames)
    if smooth < 0 or (smooth > 1 and smooth % 2 == 0):
        raise ValueError('smooth_frames must be 0, 1 or an odd integer >= 3')
    if smooth <= 1:
        return power.copy()
    n_frames = power.size
    radius = smooth // 2
    total = np.zeros(n_frames, dtype=np.float64)
    for offset in range(-radius, radius + 1):
        lo, hi = max(0, -offset), min(n_frames, n_frames - offset)
        if hi > lo:
            total[lo:hi] += power[lo + offset:hi + offset]
    return total / smooth


def power_to_db(power) -> np.ndarray:
    """``10 * log10(power + POWER_EPS)`` as float64."""
    return 10.0 * np.log10(np.asarray(power, dtype=np.float64) + POWER_EPS)


def band_envelope_db(wave, rate: int = SAMPLE_RATE, *, band_hz=BAND_HZ, n_fft: int = N_FFT,
                     hop: int = HOP, smooth_frames: int = 3) -> np.ndarray:
    """Per-frame band power in dB (float64, length ``1 + len(wave) // hop``).

    :func:`band_power`, then (``smooth_frames`` > 1, odd) :func:`smooth_power`
    in the POWER domain, then :func:`power_to_db`.
    """
    smooth = 1 if smooth_frames is None else int(smooth_frames)
    if smooth < 0 or (smooth > 1 and smooth % 2 == 0):
        raise ValueError('smooth_frames must be 0, 1 or an odd integer >= 3')
    power = band_power(wave, rate, band_hz=band_hz, n_fft=n_fft, hop=hop)
    return power_to_db(smooth_power(power, smooth))


def noise_floor_db(envelope_db, percentile: float = FLOOR_PERCENTILE) -> float:
    """Noise floor of a clip: the given percentile of its dB envelope."""
    env = np.asarray(envelope_db, dtype=np.float64).reshape(-1)
    if env.size == 0:
        return 10.0 * math.log10(POWER_EPS)
    return float(np.percentile(env, float(percentile)))


# ----------------------------------------------------------------------------
# Audio file reading (stdlib first)
# ----------------------------------------------------------------------------

def _pcm_to_float(raw: bytes, width: int) -> np.ndarray:
    if width == 1:   # 8-bit WAV is unsigned
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if width == 2:
        return np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    if width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        value = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        value = np.where(value >= (1 << 23), value - (1 << 24), value)
        return value.astype(np.float32) / float(1 << 23)
    if width == 4:
        return (np.frombuffer(raw, dtype='<i4').astype(np.float64) / float(1 << 31)).astype(np.float32)
    raise ValueError(f'unsupported PCM sample width: {width} bytes')


def read_audio(path) -> tuple[np.ndarray, int]:
    """Read audio as ``(float32 array of shape (n, channels), rate)``.

    Integer-PCM WAV (8/16/24/32-bit, e.g. DogSpeak's PCM16 mono 16 kHz) is read
    with the standard-library ``wave`` module and scaled like soundfile's
    float32 output (``int16 / 32768`` etc.).  Other formats (float WAV, FLAC,
    ...) fall back to ``soundfile`` only if it is installed; otherwise a clear
    error is raised.
    """
    path = Path(path)
    try:
        with _wave.open(str(path), 'rb') as stream:
            channels = stream.getnchannels()
            width = stream.getsampwidth()
            rate = stream.getframerate()
            raw = stream.readframes(stream.getnframes())
    except (_wave.Error, EOFError) as exc:
        try:
            import soundfile
        except ImportError:
            raise RuntimeError(f'{path}: not an integer-PCM WAV readable by the stdlib wave module '
                               f'({exc}); install-free reading supports PCM WAV only') from exc
        audio, rate = soundfile.read(str(path), dtype='float32', always_2d=True)
        return np.ascontiguousarray(audio, dtype=np.float32), int(rate)
    if channels < 1:
        raise ValueError(f'{path}: WAV reports {channels} channels')
    usable = (len(raw) // (width * channels)) * width * channels
    samples = _pcm_to_float(raw[:usable], width)
    return np.ascontiguousarray(samples.reshape(-1, channels)), int(rate)
