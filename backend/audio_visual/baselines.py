"""Pinned CPU category baselines; importing this module loads neither framework."""
import hashlib
from copy import deepcopy
from pathlib import Path

from .categories import class_map
from .contracts import seconds
from .audio_preprocessing import channel_scoring_options, detection_views, preprocessing_options


WINDOW_BATCH = 32


def cpu_threads(config):
    """Optional ``cpu_threads`` (1-16); the reviewed default stays at two threads."""
    value = config.get('cpu_threads', 2)
    if type(value) is not int or not 1 <= value <= 16:
        raise ValueError('cpu_threads must be an integer from 1 to 16')
    return value


class Baseline:
    def __init__(self, config):
        self.config = deepcopy(config)
        model = config['model']
        preprocessing = preprocessing_options(config.get('experimental_audio_preprocessing'))
        channels = channel_scoring_options(config.get('experimental_channel_scoring'))
        if preprocessing['enabled'] and model != 'panns':
            raise ValueError('Experimental bounded gain is reviewed only for the PANNs baseline')
        if channels['enabled'] and model != 'panns':
            raise ValueError('Experimental channel scoring is reviewed only for the PANNs baseline')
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
            torch.set_num_threads(cpu_threads(config))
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
        views, preprocessing = detection_views(
            waveform, self.rate, config.get('experimental_audio_preprocessing'))
        window = int(seconds(config['window_seconds']) * self.rate)
        hop = int(seconds(config['hop_seconds']) * self.rate)
        if window <= 0 or hop <= 0 or hop > window:
            raise ValueError('Invalid model window/hop')
        if config['model'] == 'yamnet':
            scores = self.model(views[0])[0].numpy()
            return [{'start_seconds': str(seconds(i * hop) / self.rate),
                     'end_seconds': str(seconds(i * hop + window) / self.rate),
                     'right_padding_model_samples': max(0, i * hop + window - len(waveform)),
                     'scores': row.astype(float).tolist()} for i, row in enumerate(scores)]
        import torch
        results = []
        # Avoid an extra fully redundant final window. Pad only missing tail samples.
        starts = list(range(0, max(1, len(waveform) - window + hop), hop))
        with torch.inference_mode():
            # Windows are independent (eval-mode BatchNorm, no cross-sample ops), so
            # scoring them in batches gives the same per-window scores much faster.
            per_view = []
            for view in views:
                outputs = []
                for offset in range(0, len(starts), WINDOW_BATCH):
                    segments = []
                    for start in starts[offset:offset + WINDOW_BATCH]:
                        segment = view[start:start + window]
                        if len(segment) < window:
                            segment = np.pad(segment, (0, window - len(segment)))
                        segments.append(segment)
                    outputs.append(self.model(torch.from_numpy(np.stack(segments)))['clipwise_output'])
                per_view.append(torch.cat(outputs))
            fused = per_view[0] if len(per_view) == 1 else torch.maximum(per_view[0], per_view[1])
            for start, row in zip(starts, fused):
                result = {'start_seconds': str(seconds(start) / self.rate),
                                'end_seconds': str(seconds(start + window) / self.rate),
                                'right_padding_model_samples': max(0, start + window - len(waveform)),
                                'scores': row.numpy().astype(float).tolist()}
                if preprocessing['status'] != 'disabled':
                    result['experimental_audio_preprocessing'] = preprocessing
                results.append(result)
        return results
