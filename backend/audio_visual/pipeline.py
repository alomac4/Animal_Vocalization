"""Bounded offline M1 analysis; no serving jobs, persistence or source attribution."""
import hashlib
from copy import deepcopy
import importlib.metadata
import json
import platform
try:
    import resource
except ImportError:  # The existing server can run on Windows.
    resource = None
import time

from .baselines import Baseline
from .audio_preprocessing import channel_model_views, channel_scoring_options, fuse_score_windows
from .contracts import AudioClock, VideoFrame, seconds, integer
from .events import propose
from .media import Cancelled, decode_audio, inspect_media, run_tool


def load_model(config):
    if config['model'] == 'panns_sed':
        from .sed import SoundEventModel
        return SoundEventModel(config)
    return Baseline(config)


def analyze_source(source, config, *, model=None, cancel=None):
    """Return artifacts for one bounded source; callers may reuse a frozen model."""
    started = time.monotonic()
    if cancel is not None and cancel.is_set():
        raise Cancelled('Audio analysis cancelled')
    pcm_budget = config.get('max_pcm_bytes', 16*1024*1024)
    integer(pcm_budget, 'PCM byte budget', 1)
    if pcm_budget > 128*1024*1024:
        raise ValueError('PCM pilot budget exceeds 128 MiB per view')
    metadata = inspect_media(source, cancel=cancel)
    audio = decode_audio(source, metadata, model_rate=config['model_rate'], cancel=cancel,
                         max_pcm_bytes=pcm_budget)
    recording_id = 'rec_' + metadata['source_sha256'][:24]
    windows, events = [], []
    if audio is not None and audio['metadata']['original_sample_frames']:
        if model is None:
            model = load_model(config)
        if model.config != config:
            raise ValueError('Cannot reuse a model with another configuration')
        windows = (model.score(audio['model_pcm'], cancel=cancel) if config['model']=='panns_sed'
                   else model.score(audio['model_pcm']))
        channel_options=channel_scoring_options(config.get('experimental_channel_scoring'))
        if channel_options['enabled']:
            if config['model']!='panns':
                raise ValueError('Per-channel scoring requires the reviewed PANNs baseline')
            channel_views,channel_report=channel_model_views(audio['original_pcm'],audio['metadata'],
                config['model_rate'],config.get('experimental_channel_scoring'))
            channel_results=[model.score(view) for view in channel_views]
            windows=fuse_score_windows(windows,channel_results,channel_report)
            audio['metadata']['experimental_channel_scoring']=channel_report
        if cancel is not None and cancel.is_set():
            raise Cancelled('Audio analysis cancelled')
        original = metadata['audio']
        if (original['decoded_start_pts'] is None or original['clock_status'] != 'available') and config['audio_to_video_offset_seconds'] is not None:
            raise ValueError('Cannot align video without a contiguous decoded audio origin')
        start = (original['decoded_start_pts'] or 0) * seconds(original['time_base'])
        clock = AudioClock(original['sample_rate'], audio['metadata']['original_sample_frames'],
                           original['channels'], start)
        frames = [VideoFrame(**row) for row in metadata['video_pts']]
        events = propose(recording_id, clock, windows, model.classes, config['category_mids'],
                         config['proposal_thresholds'], frames,
                         config['audio_to_video_offset_seconds'], config['top_k'])
    boundary_status = 'sed_native_grid_unvalidated' if config['model'] == 'panns_sed' else 'coarse_model_windows_only'
    if config['model'] == 'panns_sed':
        for event in events:
            event['boundary_status'] = boundary_status
            event['model_native_stride_samples'] = 10240
    packages = ['numpy', 'torch', 'torchlibrosa'] if config['model'] != 'yamnet' else ['numpy', 'tensorflow-cpu', 'keras']
    if config.get('experimental_channel_scoring',{}).get('enabled') is True:
        packages.append('scipy')
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    metadata.update(recording_id=recording_id, config=deepcopy(config),
                    config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    config_hash_convention='canonical_json_sorted_keys',
                    pcm=audio['metadata'] if audio else None,
                    python=platform.python_version(), hardware=platform.machine(),
                    package_versions=versions,
                    ffprobe_version=run_tool(['ffprobe', '-version'], cancel=cancel).decode().splitlines()[0],
                    ffmpeg_version=run_tool(['ffmpeg', '-version'], cancel=cancel).decode().splitlines()[0],
                    wall_seconds=time.monotonic()-started,
                    peak_rss_kib=peak_rss_kib(),
                    error_count=0, calibration_status='uncalibrated', boundary_status=boundary_status)
    return metadata, events, windows


def peak_rss_kib():
    """Optional process high-water mark; Windows has no stdlib resource module."""
    if resource is None:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / 1024 if platform.system() == 'Darwin' else value
