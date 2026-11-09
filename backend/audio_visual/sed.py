"""Experimental PANNs SED output on its native 320 ms segment grid.

The upstream 10 ms framewise array repeats each segment score 32 times. That
array is deliberately not used as precise boundary evidence. Native grid edges
are reporting bins, not the model's full receptive field or ground-truth onsets.
"""
import hashlib
from copy import deepcopy
from pathlib import Path

from .categories import class_map
from .contracts import integer


class SoundEventModel:
    sample_rate = 32000
    feature_hop_samples = 320
    native_stride_features = 32
    native_stride_samples = feature_hop_samples * native_stride_features

    def __init__(self, config):
        path = Path(config['checkpoint'])
        if not path.is_file() or path.stat().st_size > 340000000:
            raise ValueError('SED checkpoint exceeds the approved pilot budget')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != config['checkpoint_sha256']:
            raise ValueError('SED checkpoint hash mismatch')
        self.config = deepcopy(config)
        if config['model_rate'] != self.sample_rate:
            raise ValueError('SED checkpoint requires 32 kHz model audio')
        integer(config['seed'], 'SED seed')
        integer(config['max_input_seconds'], 'SED maximum seconds', 1)
        if config['max_input_seconds'] > 30:
            raise ValueError('SED pilot input is limited to 30 seconds')
        self.chunk_bins = config.get('chunk_native_bins')
        self.context_bins = config.get('context_native_bins', 6)
        self.max_recording_seconds = config.get('max_recording_seconds', config['max_input_seconds'])
        integer(self.max_recording_seconds, 'SED recording limit', 1)
        if self.max_recording_seconds > 300:
            raise ValueError('SED recording pilot limit is 300 seconds')
        if self.chunk_bins is None and self.max_recording_seconds > config['max_input_seconds']:
            raise ValueError('Long recording limits require bounded chunking')
        if self.chunk_bins is not None:
            integer(self.chunk_bins, 'SED chunk bins', 1)
            integer(self.context_bins, 'SED context bins', 6)
            if (self.chunk_bins + 2*self.context_bins) * .32 > config['max_input_seconds']:
                raise ValueError('Context-expanded SED chunk exceeds forward budget')
        import torch
        from .vendor.panns.decision_level import Cnn14_DecisionLevelMax
        torch.set_num_threads(2)
        torch.manual_seed(config['seed'])
        self.model = Cnn14_DecisionLevelMax(32000, 1024, 320, 64, 50, 14000, 527).eval()
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state['model'], strict=True)
        self.classes = class_map(Path(__file__).parent / 'vendor/panns/class_labels_indices.csv')

    def _native_scores(self, waveform):
        import numpy as np
        import torch
        if len(waveform) < self.sample_rate:
            waveform = np.pad(waveform, (0, self.sample_rate-len(waveform)))
        with torch.inference_mode():
            return self.model(torch.from_numpy(waveform[None]))['segmentwise_output'][0].numpy()

    def score(self, pcm, *, cancel=None):
        import numpy as np
        from .media import Cancelled
        waveform = np.frombuffer(pcm, dtype='<f4').copy()
        if not np.isfinite(waveform).all():
            raise ValueError('Nonfinite SED input')
        original_count = len(waveform)
        if original_count > self.max_recording_seconds * self.sample_rate:
            raise ValueError('Source exceeds bounded SED recording limit')
        if cancel is not None and cancel.is_set():
            raise Cancelled('SED processing cancelled')
        if not original_count:
            return []
        padded_count = max(original_count, self.sample_rate)
        native_count = (padded_count // self.feature_hop_samples + 1) // self.native_stride_features
        retained = min(native_count, (original_count + self.native_stride_samples-1)//self.native_stride_samples)
        chunk_size = self.chunk_bins or native_count
        windows = []
        for first in range(0, retained, chunk_size):
            if cancel is not None and cancel.is_set():
                raise Cancelled('SED processing cancelled')
            last = min(retained, first + chunk_size)
            left = max(0, first-self.context_bins) * self.native_stride_samples if self.chunk_bins else 0
            right = (min(original_count, (last+self.context_bins)*self.native_stride_samples)
                     if self.chunk_bins else original_count)
            native = self._native_scores(waveform[left:right])
            if cancel is not None and cancel.is_set():
                raise Cancelled('SED processing cancelled')
            local_offset = left // self.native_stride_samples
            for i in range(first, last):
                local = i-local_offset
                if local >= len(native):
                    raise RuntimeError('SED chunk lost a native score bin')
                end = (padded_count if i == native_count-1 else (i+1)*self.native_stride_samples)
                windows.append({'start_seconds': str(i*self.native_stride_samples/self.sample_rate),
                    'end_seconds': str(end/self.sample_rate),
                    'scores': native[local].astype(float).tolist(),
                    'native_segment_index': i,
                    'right_padding_model_samples': max(0, end-original_count),
                    'timing_convention': 'native_segment_bins_not_precise_onsets',
                    'native_stride_model_samples': self.native_stride_samples,
                    'feature_hop_model_samples': self.feature_hop_samples,
                    'upstream_framewise_repetition': self.native_stride_features,
                    'source_chunk_start_model_sample': left,
                    'source_chunk_end_model_sample': right})
        return windows
