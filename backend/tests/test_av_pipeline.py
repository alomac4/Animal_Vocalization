"""Offline orchestration/provenance tests; no model weights or network access."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from backend.audio_visual import export, pipeline
from backend.audio_visual.baselines import Baseline
from backend.audio_visual.media import Cancelled
from backend.audio_visual.sed import SoundEventModel


def config_for(checkpoint='unused-local-checkpoint'):
    return {'model': 'panns', 'model_rate': 32000, 'seed': 0,
            'checkpoint': str(checkpoint), 'checkpoint_sha256': 'unused',
            'window_seconds': 1, 'hop_seconds': .5, 'top_k': 1,
            'category_mids': {'dog': ['dog_mid']}, 'proposal_thresholds': {'dog': .3},
            'audio_to_video_offset_seconds': None}


class StubScorer:
    """Only the inference leaf is substituted; sample/media/export logic is real."""
    def __init__(self, config, cancel_after_score=None):
        self.config = deepcopy(config)
        self.classes = [{'index': '0', 'mid': 'dog_mid', 'display_name': 'Dog'}]
        self.calls = 0
        self.cancel_after_score = cancel_after_score

    def score(self, pcm):
        self.calls += 1
        if self.cancel_after_score is not None:
            self.cancel_after_score.set()
        return [{'start_seconds': '0', 'end_seconds': '1', 'scores': [.8]}]


class ConstructorProvenanceTests(unittest.TestCase):
    def test_optional_resource_metadata_and_platform_units(self):
        with patch.object(pipeline, 'resource', None):
            self.assertIsNone(pipeline.peak_rss_kib())
        measured = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda value: SimpleNamespace(ru_maxrss=4096))
        with patch.object(pipeline, 'resource', measured):
            with patch.object(pipeline.platform, 'system', return_value='Darwin'):
                self.assertEqual(pipeline.peak_rss_kib(), 4)
            with patch.object(pipeline.platform, 'system', return_value='Linux'):
                self.assertEqual(pipeline.peak_rss_kib(), 4096)

    def test_both_model_constructors_snapshot_nested_config(self):
        # The test exercises real constructor hashing/config handling. Only the
        # framework/network/weights boundary is replaced, avoiding a 327 MB load.
        fake_torch = ModuleType('torch')
        fake_torch.set_num_threads = lambda count: None
        fake_torch.manual_seed = lambda seed: None
        loads = []
        def load(path, *, map_location, weights_only):
            loads.append((map_location, weights_only))
            return {'model': {}}
        fake_torch.load = load
        class FakeNetwork:
            def __init__(self, *args):
                pass
            def eval(self):
                return self
            def load_state_dict(self, state, *, strict):
                if not strict:
                    raise AssertionError('Non-strict checkpoint load')
        cnn = ModuleType('backend.audio_visual.vendor.panns.cnn6')
        cnn.Cnn6 = FakeNetwork
        sed = ModuleType('backend.audio_visual.vendor.panns.decision_level')
        sed.Cnn14_DecisionLevelMax = FakeNetwork
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'test-state.bin'
            checkpoint.write_bytes(b'tiny local framework-boundary fixture')
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            with patch.dict(sys.modules, {'torch': fake_torch,
                                         'backend.audio_visual.vendor.panns.cnn6': cnn,
                                         'backend.audio_visual.vendor.panns.decision_level': sed}):
                for constructor, kind in ((Baseline, 'panns'), (SoundEventModel, 'panns_sed')):
                    with self.subTest(model=kind):
                        config = config_for(checkpoint)
                        config.update(model=kind, checkpoint_sha256=digest, max_input_seconds=30)
                        expected = deepcopy(config)
                        model = constructor(config)
                        config['checkpoint_sha256'] = 'changed-after-loading'
                        config['category_mids']['dog'].append('changed-nested-value')
                        self.assertEqual(model.config, expected)
            self.assertEqual(loads, [('cpu', True), ('cpu', True)])


@unittest.skipUnless(shutil.which('ffprobe') and shutil.which('ffmpeg'), 'FFmpeg tools unavailable')
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'timing-only.wav'
        with wave.open(str(self.source), 'wb') as handle:
            handle.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            handle.writeframes(b'\x00\x00' * 4800)

    def test_metadata_snapshot_and_reuse_guard(self):
        config = config_for()
        model = StubScorer(config)
        original = deepcopy(config)
        metadata, events, windows = pipeline.analyze_source(self.source, config, model=model)
        expected_hash = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
        self.assertEqual(metadata['config_sha256'], expected_hash)
        self.assertEqual(metadata['pcm']['original_sample_frames'], 4800)
        self.assertEqual(events[0]['end_sample'], 4800)
        self.assertIsNone(events[0]['assigned_profile_id'])
        self.assertIsNone(events[0]['original_video_frame_indices'])
        config['checkpoint_sha256'] = 'changed'
        config['category_mids']['dog'].append('another-class')
        self.assertEqual(metadata['config'], original)
        with self.assertRaisesRegex(ValueError, 'Cannot reuse a model'):
            pipeline.analyze_source(self.source, config, model=model)
        self.assertEqual(model.calls, 1)
        self.assertEqual(len(windows), 1)

    def test_pre_cancelled_work_does_not_inspect_or_load(self):
        cancel = threading.Event()
        cancel.set()
        with patch.object(pipeline, 'inspect_media') as inspect, patch.object(pipeline, 'load_model') as load:
            with self.assertRaises(Cancelled):
                pipeline.analyze_source(self.root / 'missing.wav', config_for(), cancel=cancel)
            inspect.assert_not_called()
            load.assert_not_called()

    def test_cancellation_after_forward_does_not_return_results(self):
        cancel = threading.Event()
        config = config_for()
        model = StubScorer(config, cancel_after_score=cancel)
        with self.assertRaises(Cancelled):
            pipeline.analyze_source(self.source, config, model=model, cancel=cancel)
        self.assertEqual(model.calls, 1)

    def test_missing_audio_bypasses_model_loading(self):
        source = self.root / 'no-audio.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=16x16:r=10:d=0.2',
                        '-c:v', 'ffv1', str(source)], check=True)
        with patch.object(pipeline, 'load_model', side_effect=AssertionError('Unexpected model load')):
            metadata, events, windows = pipeline.analyze_source(source, config_for())
        self.assertIsNone(metadata['audio'])
        self.assertIsNone(metadata['pcm'])
        self.assertEqual(events, [])
        self.assertEqual(windows, [])
        self.assertEqual(metadata['video_frame_count'], 2)


class AtomicMarkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.target = self.root / 'summary.json'

    def test_publication_contains_complete_json_and_no_overwrite(self):
        payload = {'completed': [{'recording_id': 'rec_1'}], 'errors': []}
        original_link = export.os.link
        observed = []
        def inspect_publication(source, target):
            self.assertFalse(Path(target).exists())
            observed.append(json.loads(Path(source).read_text()))
            return original_link(source, target)
        with patch.object(export.os, 'link', side_effect=inspect_publication):
            export.write_json_new(self.target, payload)
        self.assertEqual(observed, [payload])
        before = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            export.write_json_new(self.target, {'replacement': True})
        self.assertEqual(self.target.read_bytes(), before)
        self.assertEqual(list(self.root.glob('.av-json-*')), [])

    def test_interrupted_flush_leaves_no_completion_marker(self):
        with patch.object(export.os, 'fsync', side_effect=OSError('Interrupted write')):
            with self.assertRaises(OSError):
                export.write_json_new(self.target, {'completed': []})
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_concurrent_writers_publish_exactly_one_complete_marker(self):
        barrier = threading.Barrier(2)
        def publish(writer):
            barrier.wait(timeout=5)
            try:
                export.write_json_new(self.target, {'writer': writer, 'payload': 'x' * 10000})
                return 'published'
            except FileExistsError:
                return 'already_exists'
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(publish, i) for i in range(2)]
            outcomes = [future.result(timeout=10) for future in futures]
        self.assertEqual(sorted(outcomes), ['already_exists', 'published'])
        marker = json.loads(self.target.read_text())
        self.assertIn(marker['writer'], (0, 1))
        self.assertEqual(marker['payload'], 'x' * 10000)
        self.assertEqual(list(self.root.glob('.av-json-*')), [])

    def test_invalid_json_never_creates_a_directory_or_marker(self):
        target = self.root / 'new-directory' / 'summary.json'
        with self.assertRaises(ValueError):
            export.write_json_new(target, {'score': float('nan')})
        self.assertFalse(target.parent.exists())


if __name__ == '__main__':
    unittest.main()
