import json
import os
from pathlib import Path
import tempfile
import unittest

from backend.audio_visual.sed import SoundEventModel


ROOT = Path(__file__).resolve().parents[2]


class SEDContractTests(unittest.TestCase):
    def test_checkpoint_hash_before_framework_load(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint'
            path.write_bytes(b'not a checkpoint')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                SoundEventModel({'checkpoint': str(path), 'checkpoint_sha256': '0' * 64})


@unittest.skipUnless(os.environ.get('AV_M1_SED_SMOKE') == '1', 'Opt-in local SED checkpoint')
class LocalSEDModelTests(unittest.TestCase):
    def test_native_grid_not_repeated_10ms_precision(self):
        model = SoundEventModel(json.loads((ROOT / 'configs/audio_visual.m1.sed.json').read_text()))
        windows = model.score(b'\x00' * (4 * 32000))
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0]['start_seconds'], '0.0')
        self.assertEqual(windows[1]['start_seconds'], '0.32')
        self.assertEqual(windows[-1]['end_seconds'], '1.0')
        self.assertTrue(all(len(w['scores']) == 527 for w in windows))
        self.assertTrue(all(w['upstream_framewise_repetition'] == 32 for w in windows))
        self.assertEqual(model.score(b''), [])
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            model.score(b'\x00\x00\xc0\x7f')


    def test_actual_chunked_scores_equal_whole_forward_and_short_padding_validates(self):
        import numpy as np
        from backend.audio_visual.refinement import _validate_native_windows
        config = json.loads((ROOT / 'configs/audio_visual.m1.sed.chunked.json').read_text())
        model = SoundEventModel(config)
        waveform = (np.random.default_rng(0).standard_normal(20*32000+17)*.02).astype('<f4')
        chunked = model.score(waveform.tobytes())
        whole = model._native_scores(waveform)
        np.testing.assert_allclose(np.asarray([w['scores'] for w in chunked]), whole, rtol=0, atol=1e-4)
        self.assertGreater(len({w['source_chunk_start_model_sample'] for w in chunked}), 1)
        short = model.score(np.zeros(3200, dtype='<f4').tobytes())
        _validate_native_windows({'sample_rate': 32000, 'sample_frames': 3200}, short)
        self.assertEqual(short[-1]['right_padding_model_samples'], 7040)


if __name__ == '__main__':
    unittest.main()
