"""Pinned CPU category baselines; importing this module loads neither framework."""
import hashlib
from copy import deepcopy
from pathlib import Path

from .categories import class_map
from .contracts import seconds


class Baseline:
    def __init__(self, config):
        self.config = deepcopy(config)
        model = config['model']
        checkpoint = Path(config['checkpoint'])
        self.checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if self.checkpoint_hash != config['checkpoint_sha256']:
            raise ValueError('Checkpoint hash mismatch')
        self.rate = config['model_rate']
        if model == 'panns':
            if self.rate != 32000 or config['window_seconds'] < 1:
                raise ValueError('Cnn6 requires the pinned 32 kHz configuration and >=1 s windows')
            import torch
            from .vendor.panns.cnn6 import Cnn6
            torch.set_num_threads(2)
            torch.manual_seed(config['seed'])
            self.model = Cnn6(32000, 1024, 320, 64, 50, 14000, 527).eval()
            weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
            self.model.load_state_dict(weights['model'], strict=True)
            self.classes = class_map(Path(__file__).parent / 'vendor/panns/class_labels_indices.csv')
        elif model == 'yamnet':
            if self.rate != 16000 or config['window_seconds'] != .975 or config['hop_seconds'] != .48:
                raise ValueError('YAMNet clock parameters must match upstream defaults')
            import tensorflow as tf
            from .vendor.yamnet import params, yamnet
            tf.config.threading.set_intra_op_parallelism_threads(2)
            tf.config.threading.set_inter_op_parallelism_threads(2)
            tf.random.set_seed(config['seed'])
            self.model = yamnet.yamnet_frames_model(params.Params())
            self.model.load_weights(str(checkpoint))
            self.classes = class_map(Path(__file__).parent / 'vendor/yamnet/yamnet_class_map.csv')
        else:
            raise ValueError('Unknown baseline')

    def score(self, pcm):
        import numpy as np
        waveform = np.frombuffer(pcm, dtype='<f4').copy()
        if not np.isfinite(waveform).all():
            raise ValueError('Model PCM must be finite')
        if not len(waveform):
            return []
        config = self.config
        window = int(seconds(config['window_seconds']) * self.rate)
        hop = int(seconds(config['hop_seconds']) * self.rate)
        if window <= 0 or hop <= 0 or hop > window:
            raise ValueError('Invalid model window/hop')
        if config['model'] == 'yamnet':
            scores = self.model(waveform)[0].numpy()
            return [{'start_seconds': str(seconds(i * hop) / self.rate),
                     'end_seconds': str(seconds(i * hop + window) / self.rate),
                     'right_padding_model_samples': max(0, i * hop + window - len(waveform)),
                     'scores': row.astype(float).tolist()} for i, row in enumerate(scores)]
        import torch
        results = []
        # Avoid an extra fully redundant final window. Pad only missing tail samples.
        starts = range(0, max(1, len(waveform) - window + hop), hop)
        with torch.inference_mode():
            for start in starts:
                segment = waveform[start:start + window]
                if len(segment) < window:
                    segment = np.pad(segment, (0, window - len(segment)))
                row = self.model(torch.from_numpy(segment[None]))['clipwise_output'][0]
                results.append({'start_seconds': str(seconds(start) / self.rate),
                                'end_seconds': str(seconds(start + window) / self.rate),
                                'right_padding_model_samples': max(0, start + window - len(waveform)),
                                'scores': row.numpy().astype(float).tolist()})
        return results
