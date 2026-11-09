import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from backend.audio_visual.event_head import (
    CATEGORIES, HEAD_VERSION, load_head, make_model, masked_bce,
    occupancy, prepare_training, save_head, split_references,
)


TORCH = importlib.util.find_spec('torch') is not None


def record(rid, category=None, group=None, split='validation'):
    return {'recording_id': rid, 'source_group_ids': [group or rid], 'split': split,
            'source_sha256': hashlib.sha256(rid.encode()).hexdigest(),
            'sample_rate': 1000, 'sample_frames': 960, 'channels': 1,
            'category_coverage': {'dog': 'complete', 'cat': 'complete'},
            'coverage_label_source': 'human_verified',
            'events': [] if category is None else [{'event_id': 'ref_'+rid, 'category': category,
                'sample_rate': 1000, 'start_sample': 0, 'end_sample': 320, 'label_source': 'human_verified'}]}


def references():
    rows = []
    for index in range(3):
        rows.extend([record('dog'+str(index), 'dog'), record('cat'+str(index), 'cat'), record('negative'+str(index))])
    return {'schema_version': '1.0', 'recordings': rows}


WINDOWS = [{'start_seconds': '0', 'end_seconds': '.32'},
           {'start_seconds': '.32', 'end_seconds': '.64'},
           {'start_seconds': '.64', 'end_seconds': '.96'}]


class DataTests(unittest.TestCase):
    def test_group_partition_is_deterministic_and_test_disjoint(self):
        refs = references()
        audit = {'schema_version': '1.0', 'recordings': [record('testsource', 'dog', split='test')]}
        first, second = split_references(refs, audit), split_references(refs, audit)
        self.assertEqual(first, second)
        self.assertEqual(sum(row['split'] == 'train' for row in first['recordings']), 6)
        self.assertEqual(sum(row['split'] == 'validation' for row in first['recordings']), 3)
        self.assertIn('previously used', first['prior_use'])
        shared = copy.deepcopy(audit)
        shared['recordings'][0]['source_group_ids'] = [refs['recordings'][0]['source_group_ids'][0]]
        with self.assertRaises(ValueError):
            split_references(refs, shared)
        refs['recordings'][0]['events'][0]['label_source'] = 'backtracked_pseudo'
        with self.assertRaises(ValueError):
            split_references(refs, audit)

    def test_exact_sample_occupancy_unions_overlapping_annotations(self):
        row = record('one', 'dog')
        row['events'][0]['end_sample'] = 200
        row['events'].append({'event_id': 'second', 'category': 'dog', 'sample_rate': 1000,
                              'start_sample': 100, 'end_sample': 300, 'label_source': 'human_verified'})
        target = occupancy(row, WINDOWS)
        self.assertAlmostEqual(float(target[0, 0]), 300/320)
        self.assertEqual(float(target[:, 1].sum()), 0)
        self.assertEqual(float(target[1:, 0].sum()), 0)

    def test_normalization_and_positive_weights_use_training_only(self):
        rows = [record('train_dog', 'dog', split='train'), record('train_cat', 'cat', split='train'),
                record('validation', 'dog', split='validation')]
        refs = {'schema_version': '1.0', 'recordings': rows}
        data = {row['recording_id']: {'windows': WINDOWS, 'features': np.ones((3, 527), np.float32)} for row in rows}
        data['validation']['features'][:] = 100000
        train, validation, mean, std, weights = prepare_training(refs, data)
        self.assertEqual(set(train), {'train_dog', 'train_cat'})
        self.assertEqual(validation, ['validation'])
        np.testing.assert_array_equal(mean, np.ones(527))
        np.testing.assert_allclose(std, .1)
        np.testing.assert_allclose(weights, [5, 5])
        # Arbitrary validation feature/label changes cannot change frozen train statistics.
        data['validation']['features'][:] = -100000
        rows[2]['events'] = []
        changed = prepare_training(refs, data)
        np.testing.assert_array_equal(changed[2], mean)
        np.testing.assert_array_equal(changed[3], std)
        np.testing.assert_array_equal(changed[4], weights)


@unittest.skipUnless(TORCH, 'Existing PyTorch dependency unavailable')
class ModelTests(unittest.TestCase):
    def test_masked_padding_has_zero_gradient(self):
        import torch
        logits = torch.zeros((1, 2, 3), requires_grad=True)
        targets = torch.tensor([[[1., 0., 1.], [0., 1., 1.]]])
        mask = torch.tensor([[[1., 1., 0.]]])
        loss = masked_bce(logits, targets, mask, torch.ones(2))
        self.assertAlmostEqual(float(loss.detach()), math.log(2), places=6)
        loss.backward()
        self.assertEqual(float(logits.grad[:, :, 2].abs().sum()), 0)
        self.assertGreater(float(logits.grad[:, :, :2].abs().sum()), 0)
        with self.assertRaises(ValueError):
            masked_bce(logits, targets, torch.zeros_like(mask), torch.ones(2))

    def test_npz_shape_hash_provenance_and_safe_roundtrip(self):
        model = make_model()
        state = {key: value.detach().numpy() for key, value in model.state_dict().items()}
        provenance = {'model_fingerprint_sha256': 'a'*64, 'class_map_sha256': 'b'*64, 'runs': []}
        refs = references()
        for row in refs['recordings']:
            row['split'] = 'train' if row['recording_id'] != 'cat0' else 'validation'
        fitted = {'mean': np.zeros(527, np.float32), 'std': np.ones(527, np.float32),
                  'positive_weights': np.ones(2, np.float32),
                  'train_ids': [row['recording_id'] for row in refs['recordings'] if row['split'] == 'train'],
                  'validation_ids': ['cat0'],
                  'best': {'state': state, 'epoch': 1, 'threshold': .5, 'validation_report': {}},
                  'history': [], 'epochs_completed': 1, 'wall_seconds': 0.1}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report = save_head(root, fitted, refs, provenance)
            (root/'partition.json').write_text(json.dumps(refs))
            (root/'head.json').write_text(json.dumps(report))
            loaded, mean, std, checkpoint = load_head(root, provenance)
            self.assertEqual(checkpoint['head_version'], HEAD_VERSION)
            np.testing.assert_array_equal(mean, fitted['mean'])
            np.testing.assert_array_equal(std, fitted['std'])
            for key, value in loaded.state_dict().items():
                np.testing.assert_array_equal(value.detach().numpy(), state[key])
            with self.assertRaises(ValueError):
                load_head(root, {**provenance, 'class_map_sha256': 'c'*64})
            altered = copy.deepcopy(refs)
            altered['recordings'][0]['source_group_ids'] = ['changed']
            (root/'partition.json').write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, 'partition hash'):
                load_head(root, provenance)
            (root/'partition.json').write_text(json.dumps(refs))
            report['threshold'] = .123
            (root/'head.json').write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                load_head(root, provenance)
            report['threshold'] = .5
            (root/'head.json').write_text(json.dumps(report))
            with (root/'weights.npz').open('ab') as handle:
                handle.write(b'corrupt')
            with self.assertRaises(ValueError):
                load_head(root, provenance)


if __name__ == '__main__':
    unittest.main()
