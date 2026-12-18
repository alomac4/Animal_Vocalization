"""Synthetic dense-bark mixtures and frame targets for the bark-peak counter.

RESEARCH CODE ONLY (numpy + stdlib only: no scipy, soundfile or torch import, so
it runs under both the CPU audio interpreter and the CUDA training interpreter).

What this module does
---------------------
``make_mixture`` builds a few seconds of audio from isolated single barks and
returns the exact time of every bark's peak, start and end, so a small model can
learn to find bark PEAKS even where barks overlap (dense bouts).  The frame
targets (``heatmap_targets`` / ``activity_targets``) use the shared centred
10 ms framing: frame ``i`` is centred at ``i * HOP / SAMPLE_RATE`` seconds and a
waveform of ``n`` samples has ``1 + n // HOP`` frames.

Important caveats
-----------------
* Labels are AUTOMATIC.  Every bark placed here is an isolated DogSpeak bark that
  ``scripts.bark_peaks.isolate`` found by envelope rules; its start/peak/end come
  from that measurement, not from human annotation.  Errors in that measurement
  propagate into every synthetic label.
* DogSpeak is licensed CC BY-NC-SA 4.0: noncommercial research data.  Mixtures,
  caches and models derived from it inherit that restriction.
* Accuracy measured on these synthetic mixtures is NOT real-world accuracy.  Real
  recordings (owner clips with Audacity labels) must be evaluated separately.
* ``dog_ids`` in the returned dict are bookkeeping of which source recording a
  synthetic bark came from.  A bark count never identifies which dog barked, and
  nothing here verifies individual vocalizer identity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from scripts.bark_peaks import FRAME_SECONDS, HOP, SAMPLE_RATE

__all__ = [
    'BarkClip',
    'MixConfig',
    'bark_clip_from_cut',
    'frame_count',
    'make_mixture',
    'heatmap_targets',
    'activity_targets',
]

# Fixed augmentation constants that are not part of MixConfig (documented so the
# training run's provenance can record them).
BOUT_EDGE_S = 0.2                 # bouts may start/end up to this far outside the mixture
SINGLE_EDGE_MARGIN_S = 0.02       # a 'single' bark's peak is kept this far inside the mixture
NOISE_COLORS = ('white', 'pink', 'brown')
NOISE_LOW_HZ = 20.0               # pink/brown spectral slope is flattened below this frequency
BACKGROUND_CROP_PROB = 0.5        # when backgrounds are given, chance of adding a crop
BACKGROUND_COLORED_ATTEN_DB = (0.0, 30.0)  # colored-noise attenuation under a background crop
REVERB_DRR_DB_RANGE = (0.0, 12.0)  # direct-to-reverberant energy ratio of the synthetic RIR
REVERB_MAX_S = 1.0                # synthetic RIR length cap
CLIP_DB_RANGE = (1.0, 12.0)       # hard-clip threshold, dB below the pre-clip peak
_RMS_FLOOR = 1e-12


@dataclass(frozen=True, eq=False)
class BarkClip:
    """One isolated bark cut, float32 mono at 16 kHz.

    ``*_offset_s`` are seconds relative to ``wave[0]``.  ``eq=False`` keeps the
    default identity comparison/hash (an ndarray field cannot be compared with
    ``==`` element-wise inside a generated ``__eq__``).
    """

    wave: np.ndarray
    peak_offset_s: float
    start_offset_s: float
    end_offset_s: float
    dog_id: str
    breed: str

    def __post_init__(self) -> None:
        wave = np.ascontiguousarray(np.asarray(self.wave, dtype=np.float32).reshape(-1))
        if wave.size == 0:
            raise ValueError('BarkClip.wave is empty')
        if not np.all(np.isfinite(wave)):
            raise ValueError('BarkClip.wave contains non-finite samples')
        start, peak, end = (float(self.start_offset_s), float(self.peak_offset_s),
                            float(self.end_offset_s))
        if not all(math.isfinite(v) for v in (start, peak, end)):
            raise ValueError('BarkClip offsets must be finite')
        if not start <= peak <= end:
            raise ValueError(f'BarkClip offsets must satisfy start <= peak <= end, '
                             f'got {start}, {peak}, {end}')
        if not 0.0 <= peak <= wave.size / SAMPLE_RATE:
            raise ValueError('BarkClip peak offset lies outside the waveform')
        object.__setattr__(self, 'wave', wave)
        object.__setattr__(self, 'start_offset_s', start)
        object.__setattr__(self, 'peak_offset_s', peak)
        object.__setattr__(self, 'end_offset_s', end)
        object.__setattr__(self, 'dog_id', str(self.dog_id))
        object.__setattr__(self, 'breed', str(self.breed))


def bark_clip_from_cut(cut_wave: np.ndarray, *, cut_start_s: float, start_s: float,
                       peak_s: float, end_s: float, dog_id: str, breed: str) -> BarkClip:
    """Convenience: build a BarkClip from a cached cut and source-clip times.

    ``start_s``/``peak_s``/``end_s``/``cut_start_s`` are seconds in the ORIGINAL
    recording (as written by ``find_isolated_barks``); offsets become relative to
    the cut's first sample.
    """
    base = float(cut_start_s)
    return BarkClip(wave=cut_wave, peak_offset_s=float(peak_s) - base,
                    start_offset_s=float(start_s) - base, end_offset_s=float(end_s) - base,
                    dog_id=dog_id, breed=breed)


def _check_range(name: str, value: Sequence[float], *, low: float | None = None) -> None:
    if len(value) != 2:
        raise ValueError(f'{name} must be a (low, high) pair')
    a, b = float(value[0]), float(value[1])
    if not (math.isfinite(a) and math.isfinite(b)) or a > b:
        raise ValueError(f'{name} must be finite with low <= high, got {value}')
    if low is not None and a < low:
        raise ValueError(f'{name} must be >= {low}, got {value}')


@dataclass(frozen=True)
class MixConfig:
    """Mixture sampling parameters.

    Intervals are PEAK-TO-PEAK times between consecutive barks of ONE dog's bout;
    different dogs' bouts are placed independently and may overlap in time.

    Mixture type is drawn once: ``empty`` with ``empty_prob`` (noise only),
    ``single`` with ``single_prob`` (exactly one bark), otherwise one bout per
    chosen dog with the dog count drawn from ``dog_count_probs`` (index 0 = one
    dog, normalised to sum to 1, capped at the number of dogs in the pool).

    Gains: each dog gets a level offset uniform in +/- ``gain_jitter_db`` and each
    bark an additional jitter uniform in +/- ``gain_jitter_db / 2``, applied to
    clips first normalised to unit RMS over their own [start, end] region.

    ``level_dbfs_range`` is the final PEAK level (max |sample|) in dBFS, so a
    mixture never exceeds full scale.
    """

    duration_s: float = 6.0
    dog_count_probs: tuple[float, ...] = (0.6, 0.3, 0.1)
    barks_per_bout: tuple[int, int] = (2, 12)
    interval_range_s: tuple[float, float] = (0.10, 1.5)
    short_interval_prob: float = 0.5
    short_interval_range_s: tuple[float, float] = (0.10, 0.30)
    gain_jitter_db: float = 6.0
    snr_db_range: tuple[float, float] = (-5.0, 30.0)
    reverb_prob: float = 0.4
    rt60_range_s: tuple[float, float] = (0.1, 0.6)
    clip_prob: float = 0.1
    empty_prob: float = 0.05
    single_prob: float = 0.1
    level_dbfs_range: tuple[float, float] = (-35.0, -3.0)
    # v2 hard negatives. Defaults reproduce v1 exactly (no extra random draws).
    # ``negative_prob``: mixture holds no bark at all, only real background and
    # non-bark foreground sounds. ``background_prob``: chance of a real background
    # crop when backgrounds are supplied. ``distractor_prob``: chance of adding
    # ``distractors_per_mix`` non-bark foreground crops (unlabelled: they must not
    # produce peaks), each ``distractor_seconds_range`` long at
    # ``distractor_level_db_range`` relative to the barks' RMS.
    negative_prob: float = 0.0
    background_prob: float = BACKGROUND_CROP_PROB
    distractor_prob: float = 0.0
    distractors_per_mix: tuple[int, int] = (1, 4)
    distractor_level_db_range: tuple[float, float] = (-10.0, 6.0)
    distractor_seconds_range: tuple[float, float] = (0.15, 1.5)

    def __post_init__(self) -> None:
        for name in ('negative_prob', 'background_prob', 'distractor_prob'):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'{name} must lie in [0, 1]')
        lo, hi = self.distractors_per_mix
        if int(lo) != lo or int(hi) != hi or lo < 1 or hi < lo:
            raise ValueError('distractors_per_mix must be integers with 1 <= low <= high')
        _check_range('distractor_level_db_range', self.distractor_level_db_range)
        _check_range('distractor_seconds_range', self.distractor_seconds_range, low=0.01)
        if not (math.isfinite(self.duration_s) and self.duration_s > 0):
            raise ValueError('duration_s must be positive')
        probs = np.asarray(self.dog_count_probs, dtype=np.float64)
        if probs.ndim != 1 or probs.size == 0 or np.any(~np.isfinite(probs)) \
                or np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError('dog_count_probs must be non-empty, non-negative, with a positive sum')
        lo, hi = self.barks_per_bout
        if int(lo) != lo or int(hi) != hi or lo < 1 or hi < lo:
            raise ValueError('barks_per_bout must be integers with 1 <= low <= high')
        _check_range('interval_range_s', self.interval_range_s, low=0.0)
        _check_range('short_interval_range_s', self.short_interval_range_s, low=0.0)
        _check_range('snr_db_range', self.snr_db_range)
        _check_range('rt60_range_s', self.rt60_range_s, low=1e-3)
        _check_range('level_dbfs_range', self.level_dbfs_range)
        if self.level_dbfs_range[1] > 0.0:
            raise ValueError('level_dbfs_range must not exceed 0 dBFS')
        for name in ('short_interval_prob', 'reverb_prob', 'clip_prob', 'empty_prob', 'single_prob'):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'{name} must lie in [0, 1]')
        if self.empty_prob + self.single_prob > 1.0 + 1e-12:
            raise ValueError('empty_prob + single_prob must not exceed 1')
        if not (math.isfinite(self.gain_jitter_db) and self.gain_jitter_db >= 0):
            raise ValueError('gain_jitter_db must be non-negative')


def frame_count(n_samples: int, hop: int = HOP) -> int:
    """Number of centred frames for ``n_samples`` samples: ``1 + n // hop``."""
    return 1 + int(n_samples) // int(hop)


def _unit_rms_wave(clip: BarkClip) -> np.ndarray:
    """Clip waveform (float64) scaled to unit RMS over its [start, end] region."""
    wave = clip.wave.astype(np.float64)
    lo = max(0, int(math.floor(clip.start_offset_s * SAMPLE_RATE)))
    hi = min(wave.size, int(math.ceil(clip.end_offset_s * SAMPLE_RATE)))
    region = wave[lo:hi] if hi > lo else wave
    rms = float(np.sqrt(np.mean(region * region)))
    return wave / rms if rms > _RMS_FLOOR else wave


def _add_at(track: np.ndarray, src: np.ndarray, place: int) -> None:
    """Add ``src`` into ``track`` starting at sample ``place`` (may be negative)."""
    src_lo = max(0, -place)
    dst_lo = max(0, place)
    length = min(src.size - src_lo, track.size - dst_lo)
    if length > 0:
        track[dst_lo:dst_lo + length] += src[src_lo:src_lo + length]


def _colored_noise(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    """Unit-RMS white/pink/brown noise (float64), DC removed for pink/brown."""
    white = rng.standard_normal(n)
    if color == 'white':
        noise = white
    else:
        exponent = 1.0 if color == 'pink' else 2.0
        spectrum = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
        scale = 1.0 / np.power(np.maximum(freqs, NOISE_LOW_HZ), exponent / 2.0)
        scale[0] = 0.0
        noise = np.fft.irfft(spectrum * scale, n=n)
    rms = float(np.sqrt(np.mean(noise * noise))) if n else 0.0
    return noise / rms if rms > _RMS_FLOOR else noise


def _usable_indices(clips) -> list[int]:
    """Indices of non-empty clips without decoding them when lengths are known.

    Memory-mapped stores (``NegativeList``) expose ``lengths``; decoding every
    clip for every mixture would make synthesis CPU-bound.
    """
    lengths = getattr(clips, 'lengths', None)
    if lengths is not None:
        return [int(i) for i in np.flatnonzero(np.asarray(lengths) > 0)]
    return [i for i, clip in enumerate(clips) if np.asarray(clip).size > 0]


def _background_crop(backgrounds: Sequence[np.ndarray], n: int,
                     rng: np.random.Generator) -> np.ndarray | None:
    """Random crop (tiled when too short) of one provided background, unit RMS."""
    usable = _usable_indices(backgrounds)
    if not usable:
        return None
    bg = np.asarray(backgrounds[usable[int(rng.integers(len(usable)))]], dtype=np.float64)
    if bg.ndim > 1:  # (n, channels) -> mono
        bg = bg.reshape(bg.shape[0], -1).mean(axis=1)
    bg = np.nan_to_num(bg, nan=0.0, posinf=0.0, neginf=0.0)
    if bg.size >= n:
        offset = int(rng.integers(0, bg.size - n + 1))
        crop = bg[offset:offset + n].copy()
    else:
        offset = int(rng.integers(0, bg.size))
        crop = np.resize(np.roll(bg, -offset), n)
    rms = float(np.sqrt(np.mean(crop * crop)))
    return crop / rms if rms > _RMS_FLOOR else None


def _exponential_rir(rt60_s: float, drr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic room impulse response: unit direct path + exponentially decaying noise.

    The tail amplitude decays 60 dB over ``rt60_s``; its energy is set so the
    direct-to-reverberant ratio equals ``drr_db``.  The direct path sits at sample
    0, so convolving leaves the bark peak times unchanged.
    """
    length = max(2, int(round(min(rt60_s, REVERB_MAX_S) * SAMPLE_RATE)))
    t = np.arange(length) / SAMPLE_RATE
    tail = rng.standard_normal(length) * np.exp(-3.0 * math.log(10.0) * t / rt60_s)
    tail[0] = 0.0
    energy = float(np.sum(tail * tail))
    if energy > 0:
        tail *= math.sqrt(10.0 ** (-drr_db / 10.0) / energy)
    tail[0] = 1.0
    return tail


def _next_fast_len(target: int) -> int:
    """Smallest ``2**a * 3**b * 5**c >= target`` (a fast FFT length for numpy's pocketfft)."""
    target = int(target)
    if target <= 1:
        return 1
    best = 1 << (target - 1).bit_length()          # power of two: always a valid candidate
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            quotient = -(-target // p35)                # ceil(target / p35)
            candidate = p35 * (1 << (quotient - 1).bit_length())
            if candidate < best:
                best = candidate
            p35 *= 3
        p5 *= 5
    return best


def _linear_convolve_head(signal: np.ndarray, kernel: np.ndarray, n: int) -> np.ndarray:
    """First ``n`` samples of the FULL linear convolution ``signal * kernel`` (float64).

    numpy.fft replacement for ``scipy.signal.fftconvolve(signal, kernel)[:n]``:
    the FFT length is at least ``len(signal) + len(kernel) - 1``, so there is no
    circular wrap-around and the result equals the direct linear convolution up
    to floating-point rounding.  Output is zero-padded if the full convolution is
    shorter than ``n``.
    """
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    kernel = np.asarray(kernel, dtype=np.float64).reshape(-1)
    n = int(n)
    out = np.zeros(max(n, 0), dtype=np.float64)
    if n <= 0 or signal.size == 0 or kernel.size == 0:
        return out
    full = signal.size + kernel.size - 1
    size = _next_fast_len(full)
    spectrum = np.fft.rfft(signal, size) * np.fft.rfft(kernel, size)
    head = np.fft.irfft(spectrum, size)[:min(n, full)]
    out[:head.size] = head
    return out


def _bout_peak_times(cfg: MixConfig, duration: float, rng: np.random.Generator) -> np.ndarray:
    """Peak times (seconds, may fall outside the mixture) of one dog's bout."""
    lo, hi = int(cfg.barks_per_bout[0]), int(cfg.barks_per_bout[1])
    count = int(rng.integers(lo, hi + 1))
    gaps = count - 1
    if gaps > 0:
        short = rng.random(gaps) < cfg.short_interval_prob
        short_iv = rng.uniform(cfg.short_interval_range_s[0], cfg.short_interval_range_s[1], gaps)
        long_iv = rng.uniform(cfg.interval_range_s[0], cfg.interval_range_s[1], gaps)
        intervals = np.where(short, short_iv, long_iv)
        relative = np.concatenate(([0.0], np.cumsum(intervals)))
    else:
        relative = np.zeros(1)
    span = float(relative[-1])
    slack = duration - span
    if slack >= 0:
        first = rng.uniform(-BOUT_EDGE_S, slack + BOUT_EDGE_S)  # mostly inside, sometimes cut by an edge
    else:
        first = rng.uniform(slack - BOUT_EDGE_S, BOUT_EDGE_S)   # bout longer than the mixture
    return first + relative


def _distractor_track(distractors: Sequence[np.ndarray], n: int, cfg: MixConfig,
                      rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Unlabelled non-bark foreground crops (5 ms fades), each unit RMS times its level."""
    track = np.zeros(n, dtype=np.float64)
    usable = _usable_indices(distractors)
    if not usable:
        return track, 0
    count = int(rng.integers(int(cfg.distractors_per_mix[0]), int(cfg.distractors_per_mix[1]) + 1))
    fade = max(1, int(0.005 * SAMPLE_RATE))
    placed = 0
    for _ in range(count):
        source = np.asarray(distractors[usable[int(rng.integers(len(usable)))]], dtype=np.float64).reshape(-1)
        length = int(round(rng.uniform(*cfg.distractor_seconds_range) * SAMPLE_RATE))
        length = max(2 * fade + 1, min(length, source.size))
        offset = int(rng.integers(0, source.size - length + 1))
        crop = np.nan_to_num(source[offset:offset + length].copy())
        rms = float(np.sqrt(np.mean(crop * crop)))
        level_db = float(rng.uniform(*cfg.distractor_level_db_range))
        place = int(rng.integers(-length // 2, n))
        if rms <= _RMS_FLOOR:
            continue
        ramp = np.linspace(0.0, 1.0, fade)
        crop[:fade] *= ramp
        crop[-fade:] *= ramp[::-1]
        _add_at(track, crop / rms * (10.0 ** (level_db / 20.0)), place)
        placed += 1
    return track, placed


def make_mixture(pool: Mapping[str, Sequence[BarkClip]], rng: np.random.Generator,
                 cfg: MixConfig = MixConfig(),
                 backgrounds: Sequence[np.ndarray] | None = None,
                 distractors: Sequence[np.ndarray] | None = None) -> dict:
    """Build one synthetic mixture with exact per-bark timing labels.

    ``pool`` maps a dog id to that dog's isolated bark clips; each bout uses only
    the chosen dog's own clips (without replacement while enough clips exist).
    Processing order: place barks (labels derived from the integer placement, so
    they are exact) -> optional synthetic RIR reverb on the summed barks (labels
    unchanged) -> colored noise (+ optional background crop) scaled to the
    sampled SNR relative to the RMS of the summed barks over the samples covered
    by any bark's [start, end] region -> optional hard clipping -> final peak
    level normalisation to ``cfg.level_dbfs_range``.

    Only barks whose PEAK lies in ``[0, duration)`` are labelled (counted); barks
    whose peak falls outside remain audible but uncounted.  Labelled starts/ends
    are clipped to ``[0, duration]``.  ``active_starts_s``/``active_ends_s`` list
    the ``[start, end]`` of EVERY placed bark that overlaps the mixture (clipped,
    sorted), so an activity target also covers the audible part of an uncounted
    edge bark.

    Returns a dict with ``wave`` (float32, ``round(duration_s * 16000)`` samples),
    ``peaks_s``/``starts_s``/``ends_s`` (float64 arrays sorted by peak and aligned),
    ``active_starts_s``/``active_ends_s`` (see above),
    ``dog_ids`` and ``breeds`` (lists aligned with the peaks), ``min_gap_s``
    (smallest labelled peak-to-peak interval, ``None`` with fewer than 2 peaks)
    and ``meta`` (augmentation choices, for diagnostics only).
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be a numpy.random.Generator')
    n = int(round(cfg.duration_s * SAMPLE_RATE))
    if n < 1:
        raise ValueError('duration_s is shorter than one sample')
    duration = n / SAMPLE_RATE
    dogs = sorted((key for key, clips in pool.items() if len(clips) > 0), key=str)
    gain = float(cfg.gain_jitter_db)

    has_distractors = bool(distractors) and len(distractors) > 0
    # Guarded so that v1 configurations consume exactly the v1 random draws.
    negative = cfg.negative_prob > 0 and rng.random() < cfg.negative_prob
    draw = rng.random()
    if negative:
        kind = 'negative'
    elif draw < cfg.empty_prob:
        kind = 'empty'
    elif draw < cfg.empty_prob + cfg.single_prob:
        kind = 'single'
    else:
        kind = 'bouts'
    if kind not in ('empty', 'negative') and not dogs:
        raise ValueError('pool contains no bark clips')

    # (dog key, clip, target peak time, gain dB)
    events: list[tuple[str, BarkClip, float, float]] = []
    n_dogs = 0
    if kind == 'single':
        dog = dogs[int(rng.integers(len(dogs)))]
        clips = pool[dog]
        clip = clips[int(rng.integers(len(clips)))]
        margin = min(SINGLE_EDGE_MARGIN_S, duration / 4.0)
        events.append((dog, clip, float(rng.uniform(margin, duration - margin)),
                       float(rng.uniform(-gain, gain))))
        n_dogs = 1
    elif kind == 'bouts':
        probs = np.asarray(cfg.dog_count_probs, dtype=np.float64)
        probs = probs / probs.sum()
        n_dogs = min(1 + int(rng.choice(probs.size, p=probs)), len(dogs))
        for dog_index in rng.choice(len(dogs), size=n_dogs, replace=False):
            dog = dogs[int(dog_index)]
            clips = pool[dog]
            dog_db = float(rng.uniform(-gain, gain))
            peaks = _bout_peak_times(cfg, duration, rng)
            picks = rng.choice(len(clips), size=peaks.size, replace=len(clips) < peaks.size)
            jitter = rng.uniform(-gain / 2.0, gain / 2.0, peaks.size)
            for t_peak, pick, jit in zip(peaks, picks, jitter):
                events.append((dog, clips[int(pick)], float(t_peak), dog_db + float(jit)))

    bark = np.zeros(n, dtype=np.float64)
    active = np.zeros(n, dtype=bool)
    labels: list[tuple[float, float, float, str, str]] = []
    sounding: list[tuple[float, float]] = []   # every placed bark's [start, end] inside the mixture
    for dog, clip, t_peak, gain_db in events:
        place = int(round((t_peak - clip.peak_offset_s) * SAMPLE_RATE))
        _add_at(bark, _unit_rms_wave(clip) * (10.0 ** (gain_db / 20.0)), place)
        origin = place / SAMPLE_RATE
        start = origin + clip.start_offset_s
        peak = origin + clip.peak_offset_s
        end = origin + clip.end_offset_s
        lo = max(0, int(math.floor(start * SAMPLE_RATE)))
        hi = min(n, int(math.ceil(end * SAMPLE_RATE)))
        if hi > lo:
            active[lo:hi] = True
        if end > 0.0 and start < duration:
            sounding.append((max(start, 0.0), min(end, duration)))
        if 0.0 <= peak < duration:
            labels.append((peak, max(start, 0.0), min(end, duration), str(dog), clip.breed))

    rt60 = None
    if events and rng.random() < cfg.reverb_prob:
        rt60 = float(rng.uniform(cfg.rt60_range_s[0], cfg.rt60_range_s[1]))
        drr = float(rng.uniform(*REVERB_DRR_DB_RANGE))
        bark = _linear_convolve_head(bark, _exponential_rir(rt60, drr, rng), n)

    color = NOISE_COLORS[int(rng.integers(len(NOISE_COLORS)))]
    noise = _colored_noise(n, color, rng)
    used_crop = False
    if backgrounds is not None and len(backgrounds) > 0 and (
            kind == 'negative' or rng.random() < cfg.background_prob):
        crop = _background_crop(backgrounds, n, rng)
        if crop is not None:
            atten = float(rng.uniform(*BACKGROUND_COLORED_ATTEN_DB))
            noise = crop + noise * (10.0 ** (-atten / 20.0))
            rms = float(np.sqrt(np.mean(noise * noise)))
            if rms > _RMS_FLOOR:
                noise = noise / rms
            used_crop = True

    snr_db = None
    noise_rms = 1.0
    bark_rms = None
    if active.any():
        bark_rms = float(np.sqrt(np.mean(bark[active] ** 2)))
        if bark_rms > _RMS_FLOOR:
            snr_db = float(rng.uniform(cfg.snr_db_range[0], cfg.snr_db_range[1]))
            noise_rms = bark_rms / (10.0 ** (snr_db / 20.0))
        else:
            bark_rms = None
    foreground = None
    n_distractors = 0
    if has_distractors and cfg.distractor_prob > 0 and (kind == 'negative' or rng.random() < cfg.distractor_prob):
        foreground, n_distractors = _distractor_track(distractors, n, cfg, rng)
        if bark_rms is not None:
            foreground *= bark_rms          # levels are relative to the barks' RMS
        elif n_distractors:
            # No bark: distractors stand above the background by the sampled SNR.
            snr_db = float(rng.uniform(cfg.snr_db_range[0], cfg.snr_db_range[1]))
            noise_rms = 1.0 / (10.0 ** (snr_db / 20.0))
    mix = bark + noise * noise_rms
    if foreground is not None:
        mix = mix + foreground

    clip_db = None
    if rng.random() < cfg.clip_prob:
        peak_abs = float(np.max(np.abs(mix)))
        if peak_abs > 0:
            clip_db = float(rng.uniform(*CLIP_DB_RANGE))
            threshold = peak_abs * (10.0 ** (-clip_db / 20.0))
            mix = np.clip(mix, -threshold, threshold)

    level_dbfs = float(rng.uniform(cfg.level_dbfs_range[0], cfg.level_dbfs_range[1]))
    peak_abs = float(np.max(np.abs(mix)))
    if peak_abs > 0:
        mix = mix * ((10.0 ** (level_dbfs / 20.0)) / peak_abs)
    wave = mix.astype(np.float32)

    labels.sort(key=lambda item: item[0])
    peaks_s = np.asarray([item[0] for item in labels], dtype=np.float64)
    starts_s = np.asarray([item[1] for item in labels], dtype=np.float64)
    ends_s = np.asarray([item[2] for item in labels], dtype=np.float64)
    min_gap = float(np.min(np.diff(peaks_s))) if peaks_s.size >= 2 else None
    sounding.sort()
    return {
        'wave': wave,
        'peaks_s': peaks_s,
        'starts_s': starts_s,
        'ends_s': ends_s,
        'active_starts_s': np.asarray([s for s, _ in sounding], dtype=np.float64),
        'active_ends_s': np.asarray([e for _, e in sounding], dtype=np.float64),
        'dog_ids': [item[3] for item in labels],
        'breeds': [item[4] for item in labels],
        'min_gap_s': min_gap,
        'meta': {
            'kind': kind,
            'n_dogs': int(n_dogs),
            'n_placed': len(events),
            'snr_db': snr_db,
            'noise_color': color,
            'background_crop': used_crop,
            'n_distractors': int(n_distractors),
            'reverb_rt60_s': rt60,
            'clip_db': clip_db,
            'level_dbfs': level_dbfs,
        },
    }


def heatmap_targets(peaks_s, n_frames: int, sigma_frames: float = 2.0) -> np.ndarray:
    """Peak heatmap: max-combined Gaussians, exactly 1.0 at ``round(peak / FRAME_SECONDS)``.

    Peaks whose centre frame falls outside ``[0, n_frames)`` (or are non-finite)
    are ignored.  Gaussians are evaluated within +/- ceil(6 sigma) frames (values
    beyond are < 2e-8 and left at 0).  ``sigma_frames <= 0`` gives isolated ones.
    """
    n_frames = int(n_frames)
    out = np.zeros(max(n_frames, 0), dtype=np.float32)
    peaks = np.asarray(peaks_s, dtype=np.float64).reshape(-1)
    peaks = peaks[np.isfinite(peaks)]
    if n_frames <= 0 or peaks.size == 0:
        return out
    centres = np.rint(peaks / FRAME_SECONDS).astype(np.int64)  # half-to-even, same as round()
    centres = np.unique(centres[(centres >= 0) & (centres < n_frames)])
    if centres.size == 0:
        return out
    sigma = float(sigma_frames)
    if sigma > 0:
        radius = int(math.ceil(6.0 * sigma))
        for c in centres:
            lo, hi = max(0, int(c) - radius), min(n_frames, int(c) + radius + 1)
            offsets = np.arange(lo, hi, dtype=np.float64) - float(c)
            values = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma)).astype(np.float32)
            np.maximum(out[lo:hi], values, out=out[lo:hi])
    out[centres] = 1.0
    return out


def activity_targets(starts_s, ends_s, n_frames: int) -> np.ndarray:
    """1.0 for frames whose centre ``i * HOP / SAMPLE_RATE`` lies within any [start, end]."""
    n_frames = int(n_frames)
    out = np.zeros(max(n_frames, 0), dtype=np.float32)
    starts = np.asarray(starts_s, dtype=np.float64).reshape(-1)
    ends = np.asarray(ends_s, dtype=np.float64).reshape(-1)
    if starts.shape != ends.shape:
        raise ValueError('starts_s and ends_s must have the same length')
    if n_frames <= 0 or starts.size == 0:
        return out
    centres = (np.arange(n_frames, dtype=np.float64) * HOP) / SAMPLE_RATE
    for start, end in zip(starts, ends):
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            continue
        lo = int(np.searchsorted(centres, start, side='left'))
        hi = int(np.searchsorted(centres, end, side='right'))
        if hi > lo:
            out[lo:hi] = 1.0
    return out
