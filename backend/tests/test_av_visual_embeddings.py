import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from backend.audio_visual.visual_embeddings import CropEmbedding, FrozenCropEncoder, cosine_similarity


class VisualEmbeddingTests(unittest.TestCase):
    def test_versions_dimensions_and_nonfinite_vectors(self):
        left = CropEmbedding('version1', (1.0, 0.0), 'x', 100, 100)
        self.assertEqual(cosine_similarity(left, left), 1)
        self.assertEqual(cosine_similarity(left, CropEmbedding('version1', (-1.0, 0.0), 'y', 100, 100)), -1)
        for right in (CropEmbedding('version2', (1.0, 0.0), 'x', 100, 100),
                      CropEmbedding('version1', (0.0,), 'x', 100, 100),
                      CropEmbedding('version1', (0.0, 0.0), 'x', 100, 100),
                      CropEmbedding('version1', (math.nan, 0.0), 'x', 100, 100)):
            with self.assertRaises(ValueError):
                cosine_similarity(left, right)

    def test_checkpoint_rejected_before_framework_load(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint'
            path.write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                FrozenCropEncoder({'checkpoint': str(path), 'checkpoint_sha256': '0' * 64})


@unittest.skipUnless(os.environ.get('AV_M2_VISUAL_SMOKE') == '1', 'Opt-in local visual checkpoint')
class LocalVisualModelTests(unittest.TestCase):
    def test_actual_local_encoder_dimensions_repeatability_and_evidence(self):
        from PIL import Image
        root = Path(__file__).resolve().parents[2]
        encoder = FrozenCropEncoder(json.loads((root/'configs/audio_visual.m2.visual_encoder.json').read_text()))
        image = Image.new('RGB', (128, 96), (10, 100, 200))
        one, two = encoder.encode([image, image])
        self.assertEqual(len(one.values), 576)
        self.assertEqual(one.pixel_sha256, two.pixel_sha256)
        self.assertAlmostEqual(cosine_similarity(one, two), 1, places=6)
        with self.assertRaises(ValueError):
            encoder.encode([image], evidence_kind='enhanced_crop')
        with self.assertRaises(ValueError):
            encoder.encode([image] * 9)


if __name__ == '__main__':
    unittest.main()
