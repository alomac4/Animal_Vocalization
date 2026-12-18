"""Default-off, bounded detection views for quiet-call experiments.

This module does not denoise, improve physical SNR, or identify a source.  The
only implemented transform is a global, peak-limited gain view kept alongside
the unchanged waveform.  A model adapter may fuse predictions from both views,
but must retain the unmodified view so preprocessing cannot erase evidence.
"""
import math

import numpy as np


_KEYS = frozenset({
    'enabled', 'mode', 'target_activity_dbfs', 'max_gain_db', 'peak_limit',
    'min_activity_to_noise_db', 'frame_milliseconds',
})
_MODE = 'bounded_gain_parallel_view'
_EPSILON = 1e-12
_CHANNEL_KEYS = frozenset({'enabled', 'mode', 'max_channels'})
_CHANNEL_MODE = 'mixture_and_channels_max'


def _finite_number(value, name, lower, upper):
    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f'Invalid experimental audio preprocessing {name}')
    return float(value)


def preprocessing_options(value):
    """Validate and normalize the optional preprocessing configuration."""
    if value is None:
        return {'enabled': False}
    if not isinstance(value, dict) or set(value) - _KEYS or type(value.get('enabled')) is not bool:
        raise ValueError('Invalid experimental audio preprocessing configuration')
    if not value['enabled']:
        if set(value) != {'enabled'}:
            raise ValueError('Disabled experimental audio preprocessing must not carry parameters')
        return {'enabled': False}
    if value.get('mode') != _MODE:
        raise ValueError('Unsupported experimental audio preprocessing mode')
    return {
        'enabled': True,
        'mode': _MODE,
        'target_activity_dbfs': _finite_number(
            value.get('target_activity_dbfs', -24), 'activity target', -50, -6),
        'max_gain_db': _finite_number(value.get('max_gain_db', 12), 'gain limit', 0, 18),
        'peak_limit': _finite_number(value.get('peak_limit', .98), 'peak limit', .5, 1),
        'min_activity_to_noise_db': _finite_number(
            value.get('min_activity_to_noise_db', 6), 'activity/noise contrast', 0, 30),
        'frame_milliseconds': _finite_number(
            value.get('frame_milliseconds', 20), 'frame duration', 10, 100),
    }


def channel_scoring_options(value):
    """Validate default-off per-channel PANNs scoring."""
    if value is None:
        return {'enabled': False}
    if not isinstance(value, dict) or set(value)-_CHANNEL_KEYS or type(value.get('enabled')) is not bool:
        raise ValueError('Invalid experimental channel scoring configuration')
    if not value['enabled']:
        if set(value)!={'enabled'}:
            raise ValueError('Disabled channel scoring must not carry parameters')
        return {'enabled': False}
    if value.get('mode')!=_CHANNEL_MODE or type(value.get('max_channels',2)) is not int:
        raise ValueError('Unsupported experimental channel scoring mode')
    maximum=value.get('max_channels',2)
    if not 1<=maximum<=4:
        raise ValueError('Experimental channel scoring supports one to four channels')
    return {'enabled':True,'mode':_CHANNEL_MODE,'max_channels':maximum}


def channel_model_views(original_pcm, metadata, model_rate, options=None):
    """Resample bounded original channels without replacing the mono mixture."""
    config=channel_scoring_options(options)
    report={'status':'disabled','mode':config.get('mode'),'channel_views':0,
            'mixture_retained':True,'score_fusion':'mono_mixture_only'}
    if not config['enabled']:
        return (),report
    channels=metadata.get('original_channels');rate=metadata.get('original_sample_rate')
    if type(channels) is not int or type(rate) is not int or channels<1 or rate<1:
        raise ValueError('Invalid original PCM metadata for channel scoring')
    values=np.frombuffer(original_pcm,dtype='<f4')
    if len(values)%channels or not np.isfinite(values).all():
        raise ValueError('Invalid interleaved PCM for channel scoring')
    if channels==1:
        return (),{**report,'status':'skipped_mono_source'}
    from math import gcd
    selected=min(channels,config['max_channels']);views=[]
    matrix=values.reshape(-1,channels)
    common=gcd(rate,model_rate)
    for index in range(selected):
        channel=np.ascontiguousarray(matrix[:,index],dtype=np.float32)
        if rate!=model_rate:
            from scipy.signal import resample_poly
            channel=resample_poly(channel,model_rate//common,rate//common).astype(np.float32)
        if not len(channel) or not np.isfinite(channel).all():
            raise ValueError('Invalid resampled channel view')
        views.append(channel.tobytes())
    return tuple(views),{**report,'status':'applied_experimental_channel_views',
        'source_channels':channels,'channel_views':selected,
        'score_fusion':'elementwise_max_mono_mixture_and_channels'}


def fuse_score_windows(mixture, channel_results, report):
    """Fuse aligned score grids while preserving the unchanged mixture result."""
    if not channel_results:
        return mixture
    fused=[]
    for index,base in enumerate(mixture):
        scores=np.asarray(base['scores'],dtype=np.float64)
        for rows in channel_results:
            if len(rows)!=len(mixture):
                raise ValueError('Channel score grid length differs from mixture')
            row=rows[index]
            if any(row.get(key)!=base.get(key) for key in
                   ('start_seconds','end_seconds','right_padding_model_samples')):
                raise ValueError('Channel score clock differs from mixture')
            other=np.asarray(row['scores'],dtype=np.float64)
            if other.shape!=scores.shape or not np.isfinite(other).all():
                raise ValueError('Invalid channel score vector')
            scores=np.maximum(scores,other)
        item=dict(base);item['scores']=scores.astype(float).tolist()
        item['experimental_channel_scoring']=dict(report);fused.append(item)
    return fused


def _rms_frames(waveform, frame_samples):
    count = (len(waveform) + frame_samples - 1) // frame_samples
    padded = np.pad(waveform.astype(np.float64, copy=False),
                    (0, count * frame_samples - len(waveform)))
    return np.sqrt(np.mean(padded.reshape(count, frame_samples) ** 2, axis=1))


def detection_views(waveform, sample_rate, options=None):
    """Return the original waveform and, when justified, one bounded gain view.

    The activity/noise values are simple frame-RMS diagnostics, not calibrated
    SNR.  Low-contrast steady backgrounds are left unchanged rather than boosted.
    """
    config = preprocessing_options(options)
    if (not isinstance(waveform, np.ndarray) or waveform.ndim != 1
            or waveform.dtype.kind != 'f' or not np.isfinite(waveform).all()):
        raise ValueError('Expected finite one-dimensional floating model PCM')
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError('Invalid preprocessing sample rate')
    # The function never mutates this view; callers already own decoded model
    # PCM, so the default-off path does not allocate a second full recording.
    original = waveform
    base = {
        'status': 'disabled' if not config['enabled'] else 'not_applied',
        'mode': config.get('mode'),
        'view_count': 1,
        'applied_gain_db': 0.0,
        'physical_snr_improvement_claimed': False,
        'score_fusion': 'unchanged_waveform_only',
    }
    if not config['enabled']:
        return (original,), base
    if not len(original):
        return (original,), {**base, 'status': 'skipped_empty'}
    frames = _rms_frames(original, max(1, round(sample_rate * config['frame_milliseconds'] / 1000)))
    activity = float(np.max(frames))
    if activity <= _EPSILON:
        return (original,), {**base, 'status': 'skipped_silence',
                             'activity_rms_dbfs': None, 'noise_rms_dbfs': None,
                             'activity_to_noise_db': None}
    noise = float(np.quantile(frames, .2))
    contrast = 20 * math.log10((activity + _EPSILON) / (noise + _EPSILON))
    diagnostic = {
        'activity_rms_dbfs': 20 * math.log10(activity),
        'noise_rms_dbfs': None if noise <= _EPSILON else 20 * math.log10(noise),
        'activity_to_noise_db': contrast,
    }
    if contrast < config['min_activity_to_noise_db']:
        return (original,), {**base, **diagnostic, 'status': 'skipped_low_contrast'}
    peak = float(np.max(np.abs(original)))
    requested = 10 ** ((config['target_activity_dbfs'] - diagnostic['activity_rms_dbfs']) / 20)
    cap = 10 ** (config['max_gain_db'] / 20)
    peak_cap = config['peak_limit'] / peak if peak > _EPSILON else cap
    gain = max(1.0, min(requested, cap, peak_cap))
    # Avoid doubling model work for a numerically valid but immaterial gain.
    if gain < 10 ** (.5 / 20):
        return (original,), {**base, **diagnostic, 'status': 'skipped_no_safe_gain'}
    enhanced = (original * gain).astype(original.dtype, copy=False)
    if not np.isfinite(enhanced).all() or float(np.max(np.abs(enhanced))) > config['peak_limit'] + 1e-6:
        raise ValueError('Bounded preprocessing exceeded its finite peak contract')
    return (original, enhanced), {
        **base, **diagnostic,
        'status': 'applied_experimental_parallel_gain',
        'view_count': 2,
        'applied_gain_db': 20 * math.log10(gain),
        'score_fusion': 'elementwise_max_original_and_gain_view',
    }
