"""Small frame-level bark PEAK / bark ACTIVITY network (torch).

RESEARCH CODE ONLY.  Every 10 ms frame the network outputs two logits:
channel 0 = "a bark peaks here" (trained against a Gaussian heatmap with the
CenterNet penalty-reduced focal loss) and channel 1 = "a bark is sounding here"
(binary cross-entropy).  Counting = picking peaks from channel 0
(``scripts.bark_peaks.decode.pick_peaks``); approximate bark start/end come from
typical rise/fall times measured on isolated barks, stored in the checkpoint
config by the trainer.

Shared framing: frame ``i`` is centred at ``i * HOP / SAMPLE_RATE`` seconds and a
waveform of ``n`` samples gives ``1 + n // HOP`` frames (``torch.stft`` with
``center=True`` and ZERO padding, ``pad_mode='constant'``, which equals the numpy
envelope's ``N_FFT // 2`` zero-padding convention).

Architecture (default ~0.27 M parameters):
  log-mel (64 HTK-scale bands, 50-8000 Hz) -> per-band BatchNorm ->
  4 x [3x3 conv, BatchNorm, ReLU, max-pool over FREQUENCY only] ->
  1x1 projection -> 5 residual dilated 1-D conv blocks (dilations 1..16) ->
  1x1 head with 2 output channels.
Time resolution is never pooled and the temporal receptive field is finite
(about +/-0.37 s), so chunked inference that discards ``overlap_s / 2`` at each
chunk edge reproduces single-pass output exactly (up to float rounding) whenever
``overlap_s / 2`` covers the receptive radius.  In eval mode BatchNorm is a fixed
per-channel affine map, so outputs never depend on other frames' statistics.

Caveats:
* Training labels are AUTOMATIC (derived from isolated DogSpeak barks found by
  envelope rules, then mixed synthetically); no human bark annotation is used.
* DogSpeak is CC BY-NC-SA 4.0 noncommercial research data; checkpoints trained
  on it inherit that restriction.
* Synthetic-mixture scores are not real-world accuracy.
* A bark count never identifies which dog barked.

Determinism: weights are initialised from an explicit ``torch.Generator`` seeded
with ``init_seed`` (independent of torch's global RNG).  The default model has
no dropout; if ``dropout > 0`` is configured, training-time dropout draws from
torch's global RNG, so the trainer must seed it (``torch.manual_seed``).
"""
from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.bark_peaks import (
    FRAME_SECONDS,
    HOP,
    MEL_FMAX,
    MEL_FMIN,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
)

__all__ = [
    'CHECKPOINT_FORMAT',
    'PEAK_CHANNEL',
    'ACTIVITY_CHANNEL',
    'mel_filterbank',
    'LogMel',
    'BarkPeakNet',
    'count_parameters',
    'peak_focal_loss',
    'activity_loss',
    'predict',
    'save_checkpoint',
    'load_checkpoint',
]

CHECKPOINT_FORMAT = 'bark_peak_net.v1'
PEAK_CHANNEL = 0
ACTIVITY_CHANNEL = 1
LOG_EPS = 1e-6
# CenterNet heatmap prior: sigmoid(-2.19) ~= 0.1 at initialisation.
PEAK_PRIOR_BIAS = -2.19


def _hz_to_mel(freq):
    """HTK mel scale: 2595 * log10(1 + f / 700)."""
    return 2595.0 * np.log10(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = MEL_FMIN, fmax: float = MEL_FMAX) -> np.ndarray:
    """Triangular mel filterbank, shape ``(n_mels, n_fft // 2 + 1)``, float32.

    HTK mel scale (the same formula as scripts/train_uta_audio_breed.py) with
    ``n_mels + 2`` equally spaced mel points between ``fmin`` and ``fmax``.
    Triangles have unit PEAK height (no Slaney area normalisation).  A band too
    narrow to contain any FFT bin gets weight 1.0 on its nearest bin so that no
    mel row is identically zero.
    """
    if not 0.0 <= fmin < fmax <= sample_rate / 2.0:
        raise ValueError('mel range must satisfy 0 <= fmin < fmax <= Nyquist')
    freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    points = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    bank = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        left, centre, right = points[m], points[m + 1], points[m + 2]
        rising = (freqs - left) / max(centre - left, 1e-9)
        falling = (right - freqs) / max(right - centre, 1e-9)
        bank[m] = np.maximum(0.0, np.minimum(rising, falling))
        if not bank[m].any():
            bank[m, int(np.argmin(np.abs(freqs - centre)))] = 1.0
    return bank.astype(np.float32)


class LogMel(nn.Module):
    """Waveform ``(B, samples)`` -> ``log(mel_power + 1e-6)`` of shape ``(B, n_mels, 1 + samples // hop)``.

    ``torch.stft(center=True, pad_mode='constant')`` with a periodic Hann window
    of ``n_fft`` samples; power spectrum ``|X|^2``; filterbank from
    :func:`mel_filterbank`.  A 1-D input is treated as a batch of one.  The window
    and filterbank are persistent buffers, so checkpoints carry the exact frontend.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, n_fft: int = N_FFT, hop: int = HOP,
                 n_mels: int = N_MELS, fmin: float = MEL_FMIN, fmax: float = MEL_FMAX,
                 eps: float = LOG_EPS) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        self.eps = float(eps)
        self.register_buffer('window', torch.hann_window(self.n_fft, periodic=True,
                                                         dtype=torch.float32))
        self.register_buffer('mel_basis', torch.from_numpy(
            mel_filterbank(sample_rate, self.n_fft, int(n_mels), float(fmin), float(fmax))))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        if wave.dim() == 1:
            wave = wave.unsqueeze(0)
        if wave.dim() != 2:
            raise ValueError(f'expected (batch, samples) waveform, got shape {tuple(wave.shape)}')
        wave = wave.float()
        if wave.shape[-1] == 0:  # 0 samples -> 1 frame, same as a single zero sample
            wave = F.pad(wave, (0, 1))
        spec = torch.stft(wave, self.n_fft, hop_length=self.hop, win_length=self.n_fft,
                          window=self.window, center=True, pad_mode='constant',
                          return_complex=True)
        power = spec.real.square() + spec.imag.square()          # (B, F, T)
        mel = torch.matmul(self.mel_basis, power)                # (B, n_mels, T)
        return torch.log(mel + self.eps)


class _TemporalBlock(nn.Module):
    """Residual dilated 1-D conv block; kernel 3 => time radius == dilation."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False)
        self.norm = nn.BatchNorm1d(channels)
        self.mix = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.norm(self.conv(x)))
        return F.relu(x + self.dropout(self.mix(y)))


class BarkPeakNet(nn.Module):
    """Waveform ``(B, samples)`` at 16 kHz -> logits ``(B, 2, 1 + samples // HOP)``.

    Channel ``PEAK_CHANNEL`` (0) = bark-peak logit, ``ACTIVITY_CHANNEL`` (1) =
    bark-activity logit.  Works for any length >= 0 samples (>= 1 frame) in eval
    mode.  All constructor arguments are stored in ``self.hparams`` (JSON-plain)
    so :func:`load_checkpoint` can rebuild the architecture.
    """

    def __init__(self, *, n_mels: int = N_MELS, cnn_channels=(16, 32, 64, 64),
                 tcn_channels: int = 96, dilations=(1, 2, 4, 8, 16), dropout: float = 0.0,
                 init_seed: int = 0) -> None:
        super().__init__()
        n_mels = int(n_mels)
        cnn_channels = tuple(int(c) for c in cnn_channels)
        dilations = tuple(int(d) for d in dilations)
        tcn_channels = int(tcn_channels)
        dropout = float(dropout)
        if not cnn_channels or min(cnn_channels) < 1:
            raise ValueError('cnn_channels must be a non-empty sequence of positive ints')
        if not dilations or min(dilations) < 1:
            raise ValueError('dilations must be a non-empty sequence of positive ints')
        freq_out = n_mels // (2 ** len(cnn_channels))
        if freq_out < 1:
            raise ValueError('n_mels too small for the number of frequency-pooling stages')
        if tcn_channels < 1 or not 0.0 <= dropout < 1.0:
            raise ValueError('invalid tcn_channels or dropout')
        self.hparams = dict(n_mels=n_mels, cnn_channels=list(cnn_channels),
                            tcn_channels=tcn_channels, dilations=list(dilations),
                            dropout=dropout, init_seed=int(init_seed))

        self.frontend = LogMel(n_mels=n_mels)
        self.input_norm = nn.BatchNorm1d(n_mels)
        stages: list[nn.Module] = []
        cin = 1
        for cout in cnn_channels:
            stages += [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                       nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=(2, 1))]
            cin = cout
        self.cnn = nn.Sequential(*stages)
        self.project = nn.Sequential(nn.Conv1d(cin * freq_out, tcn_channels, 1, bias=False),
                                     nn.BatchNorm1d(tcn_channels), nn.ReLU(inplace=True))
        self.tcn = nn.Sequential(*[_TemporalBlock(tcn_channels, d, dropout) for d in dilations])
        self.head = nn.Conv1d(tcn_channels, 2, 1)
        # Frames of context on each side that influence one output frame:
        # 3-tap convs in the CNN (1 each), dilated convs (d each), STFT half-window.
        self.receptive_radius_frames = (len(cnn_channels) + sum(dilations)
                                        + int(math.ceil((N_FFT // 2) / HOP)))
        self._init_weights(int(init_seed))

    def _init_weights(self, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, (nn.Conv1d, nn.Conv2d)):
                    fan_in = (module.in_channels // module.groups) * math.prod(module.kernel_size)
                    if module is self.head:
                        bound = 1.0 / math.sqrt(fan_in)            # PyTorch default scale
                    else:
                        bound = math.sqrt(6.0 / fan_in)            # He-uniform for ReLU paths
                    module.weight.uniform_(-bound, bound, generator=generator)
                    if module.bias is not None:
                        module.bias.zero_()
            self.head.bias[PEAK_CHANNEL] = PEAK_PRIOR_BIAS
            self.head.bias[ACTIVITY_CHANNEL] = 0.0

    def forward_features(self, logmel: torch.Tensor) -> torch.Tensor:
        """Log-mel ``(B, n_mels, T)`` -> logits ``(B, 2, T)``."""
        x = self.input_norm(logmel)
        x = self.cnn(x.unsqueeze(1))                 # (B, C, n_mels / 2^k, T)
        batch, channels, freq, frames = x.shape
        x = x.reshape(batch, channels * freq, frames)
        x = self.tcn(self.project(x))
        return self.head(x)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.forward_features(self.frontend(wave))


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def peak_focal_loss(peak_logits: torch.Tensor, heat_target: torch.Tensor,
                    alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss for the peak heatmap.

    positives (target == 1): ``-(1 - p)^alpha * log(p)``
    negatives:               ``-(1 - y)^beta * p^alpha * log(1 - p)``
    summed over all frames and normalised by the number of positives (clamped to
    at least 1, so a batch without any bark peak still gives a finite loss).
    Computed in float32 with log-sigmoid for numerical stability.
    """
    logits = peak_logits.float()
    target = heat_target.to(device=logits.device, dtype=torch.float32)
    if logits.shape != target.shape:
        raise ValueError(f'shape mismatch: logits {tuple(logits.shape)} vs target {tuple(target.shape)}')
    positive = target >= 1.0
    prob = torch.sigmoid(logits)
    pos_loss = -torch.pow(1.0 - prob, alpha) * F.logsigmoid(logits)
    neg_loss = -torch.pow(1.0 - target, beta) * torch.pow(prob, alpha) * F.logsigmoid(-logits)
    zeros = torch.zeros_like(logits)
    total = torch.where(positive, pos_loss, zeros).sum() + torch.where(positive, zeros, neg_loss).sum()
    num_pos = positive.sum().clamp_min(1).to(torch.float32)
    return total / num_pos


def activity_loss(activity_logits: torch.Tensor, activity_target: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy with logits for the activity channel."""
    logits = activity_logits.float()
    target = activity_target.to(device=logits.device, dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(logits, target)


def _forward_probs(model: nn.Module, wave: np.ndarray, device: torch.device):
    x = torch.from_numpy(np.array(wave, dtype=np.float32, copy=True)).to(device).unsqueeze(0)
    probs = torch.sigmoid(model(x)[0].float()).cpu().numpy()
    return probs[PEAK_CHANNEL], probs[ACTIVITY_CHANNEL]


def predict(model: nn.Module, wave16k: np.ndarray, *, device='cpu', chunk_s: float = 30.0,
            overlap_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Sigmoid peak and activity probabilities, each float32 of length ``1 + n // HOP``.

    ``wave16k`` must be 1-D float mono at 16 kHz.  Inputs longer than ``chunk_s``
    are split into chunks whose starts are multiples of HOP; each chunk keeps only
    its centre frames, discarding ``ceil(overlap_s / 2 / 0.01)`` frames of context
    at every interior chunk edge, so there are no seams.  The model is moved to
    ``device`` and run in eval mode; its previous train/eval mode is restored.
    """
    raw = np.asarray(wave16k)
    if raw.ndim != 1:
        raise ValueError('wave16k must be a 1-D mono waveform')
    wave = raw.astype(np.float32, copy=False)
    if not np.all(np.isfinite(wave)):
        raise ValueError('wave16k contains non-finite samples')
    if not (chunk_s > 0 and overlap_s >= 0):
        raise ValueError('chunk_s must be positive and overlap_s non-negative')
    n = wave.size
    total = 1 + n // HOP
    chunk_frames = max(1, int(round(chunk_s / FRAME_SECONDS)))
    margin = int(math.ceil(overlap_s / 2.0 / FRAME_SECONDS - 1e-9))
    device = torch.device(device)
    was_training = model.training
    model.to(device)
    model.eval()
    try:
        with torch.inference_mode():
            if total <= chunk_frames:
                peak, activity = _forward_probs(model, wave, device)
                return peak.astype(np.float32), activity.astype(np.float32)
            core = chunk_frames - 2 * margin
            if core < 1:
                raise ValueError('chunk_s must exceed overlap_s by at least one frame')
            radius = getattr(model, 'receptive_radius_frames', None)
            if radius is not None and margin < radius:
                warnings.warn(f'overlap_s/2 covers {margin} frames but the model receptive radius '
                              f'is {radius} frames; chunk boundaries may differ slightly from a '
                              f'single pass', RuntimeWarning, stacklevel=2)
            peak = np.empty(total, dtype=np.float32)
            activity = np.empty(total, dtype=np.float32)
            core_start = 0
            while core_start < total:
                core_end = min(total, core_start + core)
                first = max(0, core_start - margin)          # first global frame in the chunk
                last = min(total, core_end + margin)         # exclusive
                segment = wave[first * HOP:min(n, last * HOP)]
                p, a = _forward_probs(model, segment, device)
                peak[core_start:core_end] = p[core_start - first:core_end - first]
                activity[core_start:core_end] = a[core_start - first:core_end - first]
                core_start = core_end
            return peak, activity
    finally:
        model.train(was_training)


def _json_plain(value):
    """Round-trip through JSON so the config holds only plain, weights_only-safe types."""
    def default(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f'config value of type {type(obj).__name__} is not JSON-serialisable')
    return json.loads(json.dumps(value, default=default))


def save_checkpoint(path, model: BarkPeakNet, config: dict) -> None:
    """Save ``{'format', 'config', 'state_dict'}`` loadable with ``torch.load(weights_only=True)``.

    ``config`` must be JSON-serialisable (numpy scalars/arrays are converted).  The
    model's ``hparams`` are stored under ``config['architecture']``; a conflicting
    caller-supplied ``architecture`` raises ``ValueError``.  The caller (trainer)
    adds decode parameters such as the threshold and the train-split median
    rise/fall times.  Written to ``<path>.partial`` then atomically renamed; this
    function does not decide overwrite policy.
    """
    if not isinstance(config, dict):
        raise TypeError('config must be a dict')
    architecture = _json_plain(dict(model.hparams))
    plain = _json_plain(config)
    if 'architecture' in plain and plain['architecture'] != architecture:
        raise ValueError('config["architecture"] does not match the model hyperparameters')
    plain['architecture'] = architecture
    payload = {
        'format': CHECKPOINT_FORMAT,
        'config': plain,
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    path = Path(path)
    partial = path.with_name(path.name + '.partial')
    torch.save(payload, partial)
    os.replace(partial, path)


def load_checkpoint(path, *, map_location='cpu') -> tuple[BarkPeakNet, dict]:
    """Load a checkpoint written by :func:`save_checkpoint` (``weights_only=True``).

    Returns ``(model in eval mode, config)``.  When ``map_location`` is a device
    string or ``torch.device`` the model is moved there.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f'{path} is not a {CHECKPOINT_FORMAT} checkpoint')
    config = payload['config']
    model = BarkPeakNet(**config['architecture'])
    model.load_state_dict(payload['state_dict'])
    if isinstance(map_location, (str, torch.device)):
        model.to(map_location)
    model.eval()
    return model, config
