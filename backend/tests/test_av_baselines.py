import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.audio_visual.baselines import Baseline
from backend.audio_visual.categories import class_map


ROOT = Path(__file__).resolve().parents[2]


class BaselineContractTests(unittest.TestCase):
    def test_pinned_maps_use_different_real_indices(self):
        maps = [class_map(ROOT / path) for path in
                ('backend/audio_visual/vendor/panns/class_labels_indices.csv',
                 'backend/audio_visual/vendor/yamnet/yamnet_class_map.csv')]
        self.assertEqual([len(rows) for rows in maps], [527, 521])
        self.assertEqual([next(int(r['index']) for r in rows if r['mid'] == '/m/0bt9lr')
                          for rows in maps], [74, 69])

    def test_hash_rejected_before_framework_load(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'weights'
            checkpoint.write_bytes(b'not a model')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                Baseline({'model': 'panns', 'checkpoint': str(checkpoint), 'checkpoint_sha256': '0'*64})

    def test_cli_help_without_model_dependencies(self):
        for name in ('benchmark_audio_visual.py', 'evaluate_audio_visual.py'):
            result = subprocess.run([sys.executable, str(ROOT / 'scripts' / name), '--help'],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--dry-run', result.stdout)


@unittest.skipUnless(os.environ.get('AV_M1_MODEL_SMOKE') == '1', 'Opt-in local model smoke')
class LocalModelSmoke(unittest.TestCase):
    def test_local_panns_model(self):
        config = json.loads((ROOT / 'configs/audio_visual.m1.panns.json').read_text())
        model = Baseline(config)
        windows = model.score(b'\x00' * (4 * 32000))
        self.assertEqual(len(windows), 1)
        self.assertEqual(len(windows[0]['scores']), 527)
        self.assertTrue(all(0 <= value <= 1 for value in windows[0]['scores']))


if __name__ == '__main__':
    unittest.main()
