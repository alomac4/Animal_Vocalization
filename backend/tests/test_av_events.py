import json
from pathlib import Path
import tempfile
import unittest

from backend.audio_visual.categories import aggregate, class_map
from backend.audio_visual.contracts import AudioClock, VideoFrame
from backend.audio_visual.events import propose
from backend.audio_visual.export import write_run


CLASSES = [{'index': '0', 'mid': 'dog_mid', 'display_name': 'Dog'},
           {'index': '1', 'mid': 'bird_mid', 'display_name': 'Bird'}]
CATEGORIES = {'dog': ['dog_mid'], 'bird': ['bird_mid']}


class ProposalTests(unittest.TestCase):
    def make(self, windows, **kw):
        return propose('rec', AudioClock(100, 300, 1), windows, CLASSES,
                       CATEGORIES, {'dog': .3, 'bird': .3}, **kw)

    def test_multilabel_overlap_topk_and_determinism(self):
        windows = [{'start_seconds': '0', 'end_seconds': '1', 'scores': [.8, .7]},
                   {'start_seconds': '.5', 'end_seconds': '1.5', 'scores': [.9, .6]}]
        events = self.make(windows)
        self.assertEqual(len(events), 2)
        self.assertEqual(events, self.make(windows))
        self.assertEqual({e['proposal_category'] for e in events}, {'dog', 'bird'})
        for event in events:
            self.assertEqual((event['start_sample'], event['end_sample']), (0, 150))
            self.assertIsNone(event['assigned_profile_id'])
            self.assertIsNone(event['event_score'])
            self.assertIsNone(event['original_video_frame_indices'])
            self.assertEqual(event['boundary_status'], 'coarse_model_window')
            self.assertEqual(len(event['top_classes']), 2)

    def test_end_clamping_and_explicit_alignment(self):
        windows = [{'start_seconds': '2.9', 'end_seconds': '3.9', 'scores': [.8, .1]}]
        frames = [VideoFrame(0, 0, '1/1', '1/1'), VideoFrame(1, 1, '1/1', '2/1')]
        events = self.make(windows, frames=frames, offset_seconds=0)
        self.assertEqual(events[0]['end_sample'], 300)
        self.assertEqual(events[0]['original_video_frame_indices'], [1])

    def test_silence_and_empty(self):
        self.assertEqual(self.make([]), [])
        self.assertEqual(self.make([{'start_seconds': 0, 'end_seconds': 1, 'scores': [0, 0]}]), [])

    def test_invalid_scores_dimensions_and_unknown_classes(self):
        for scores in ([float('nan'), .5], [True, .5], [.5], [1.1, .5]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                aggregate(scores, CLASSES, CATEGORIES)
        with self.assertRaises(ValueError):
            aggregate([.5, .5], CLASSES, {'dog': ['missing']})
        with self.assertRaises(ValueError):
            self.make([{'start_seconds': 1, 'end_seconds': 0, 'scores': [.5, .5]}])

    def test_class_map_and_output_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            csv = root / 'classes.csv'
            csv.write_text('index,mid,display_name\n0,dog_mid,Dog\n1,bird_mid,Bird\n')
            self.assertEqual(class_map(csv), CLASSES)
            csv.write_text('index,mid,display_name\n1,dog_mid,Dog\n')
            with self.assertRaises(ValueError):
                class_map(csv)
            output = root / 'run'
            write_run(output, {'recording_id': 'rec'}, [], [])
            self.assertEqual((output / 'events.jsonl').read_text(), '')
            self.assertEqual(json.loads((output / 'recording.json').read_text())['recording_id'], 'rec')
            with self.assertRaises(FileExistsError):
                write_run(output, {}, [], [])
            invalid = root / 'invalid'
            with self.assertRaises(ValueError):
                write_run(invalid, {'score': float('nan')}, [], [])
            self.assertFalse(invalid.exists())


if __name__ == '__main__':
    unittest.main()
