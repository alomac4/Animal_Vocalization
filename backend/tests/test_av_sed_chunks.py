"""Scheduling/clock tests use a deterministic inference leaf, no weights/network."""
import threading
import unittest
try:
    import numpy as np
except ImportError:
    np = None

from backend.audio_visual.media import Cancelled
from backend.audio_visual.sed import SoundEventModel
from backend.audio_visual.refinement import _validate_native_windows


@unittest.skipUnless(np is not None, 'Existing numerical dependency unavailable')
class ChunkSchedulingTests(unittest.TestCase):
    def model(self, *, chunk_bins=32, max_seconds=300):
        model = object.__new__(SoundEventModel)
        model.config = {'max_input_seconds': 30}
        model.chunk_bins = chunk_bins
        model.context_bins = 6
        model.max_recording_seconds = max_seconds
        model.calls = []
        def native(waveform):
            model.calls.append(len(waveform))
            padded = np.pad(waveform, (0, max(0, 32000-len(waveform))))
            count = (len(padded)//320+1)//32
            return np.array([[float(padded[i*10240])] for i in range(count)])
        model._native_scores = native
        return model

    def test_global_bins_context_and_nonmultiple_tail_remain_distinct(self):
        length = 34*32000 + 17
        waveform = np.repeat(np.arange((length+10239)//10240, dtype=np.float32), 10240)[:length]
        model = self.model()
        values = model.score(waveform.tobytes())
        self.assertGreater(len(model.calls), 1)
        self.assertLessEqual(max(model.calls), (32+12)*10240)
        self.assertEqual([w['scores'][0] for w in values], list(range(len(values))))
        self.assertEqual(len(values), (length//320+1)//32)
        self.assertEqual(float(values[-1]['end_seconds']), length/32000)
        _validate_native_windows({'sample_rate': 32000, 'sample_frames': length}, values)

    def test_short_padding_and_single_window_equivalence(self):
        for count in (1, 3200, 22400, 32000, 330880):
            pcm = np.zeros(count, dtype='<f4').tobytes()
            chunked = self.model().score(pcm)
            whole = self.model(chunk_bins=None).score(pcm)
            self.assertEqual([(w['start_seconds'], w['end_seconds'], w['scores']) for w in chunked],
                             [(w['start_seconds'], w['end_seconds'], w['scores']) for w in whole])
            _validate_native_windows({'sample_rate': 32000, 'sample_frames': count}, chunked)

    def test_cancellation_stops_between_forward_calls(self):
        model = self.model()
        cancel = threading.Event()
        native = model._native_scores
        def cancel_after_one(waveform):
            result = native(waveform)
            cancel.set()
            return result
        model._native_scores = cancel_after_one
        with self.assertRaises(Cancelled):
            model.score(np.zeros(40*32000, dtype='<f4').tobytes(), cancel=cancel)
        self.assertEqual(len(model.calls), 1)

    def test_recording_limit_rejects_before_forward(self):
        model = self.model(max_seconds=1)
        with self.assertRaisesRegex(ValueError, 'recording limit'):
            model.score(np.zeros(32001, dtype='<f4').tobytes())
        self.assertEqual(model.calls, [])


if __name__ == '__main__':
    unittest.main()
