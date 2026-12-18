"""Bark-interval detection gate: original presentation spans, never nominal FPS."""
import json
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

from backend.detection_gate import (GATE_NAME, MAX_GATE_BYTES, FrameRanges, build_gate, load_gate,
                                    select_frames, unavailable_gate)

DIGEST = 'a' * 64


def inspected(pts, *, time_base='1/1000', last_duration=100):
    base = Fraction(time_base)
    rows = []
    for index, value in enumerate(pts):
        span = (pts[index + 1] - value) if index + 1 < len(pts) else last_duration
        rows.append({'index': index, 'pts': value, 'time_base': time_base, 'duration': str(span * base)})
    return {'source_sha256': DIGEST, 'video_frame_count': len(rows), 'video_pts': rows}


def bark(*intervals, status='ready'):
    return {'status': status, 'bark_count': len(intervals), 'events_truncated': False,
            'events': [{'start_seconds': a, 'end_seconds': b} for a, b in intervals]}


TEN_FPS = inspected(list(range(0, 3000, 100)))  # 30 frames, 3 s


class GateBuildTests(unittest.TestCase):
    def test_padded_detection_and_unpadded_display_frames(self):
        gate = build_gate(TEN_FPS, bark((.5, 1.), (1.2, 1.4)), padding_seconds=.5)
        self.assertEqual(gate['status'], 'ready')
        self.assertEqual(gate['bark_interval_count'], 2)
        # Padded spans [0, 1.5) and [0.7, 1.9) merge; frame 19 starts at 1.9.
        self.assertEqual(gate['detect_ranges'], [[0, 19]])
        # A frame starting exactly at a bark end is outside the half-open interval.
        self.assertEqual(gate['display_ranges'], [[5, 10], [12, 14]])
        self.assertEqual(gate['frame_count'], 30)
        self.assertEqual(gate['source_sha256'], DIGEST)

    def test_private_high_recall_regions_detect_but_only_public_barks_display(self):
        gate=build_gate(TEN_FPS,bark((.5,1.5)),padding_seconds=0,
                        display_bark=bark((.8,1.)))
        self.assertEqual(gate['detection_interval_count'],1)
        self.assertEqual(gate['bark_interval_count'],1)
        self.assertEqual(gate['detect_ranges'],[[5,15]])
        self.assertEqual(gate['display_ranges'],[[8,10]])
        private_only=build_gate(TEN_FPS,bark((.5,1.5)),padding_seconds=0,display_bark=bark())
        self.assertEqual(private_only['status'],'ready')
        self.assertEqual(private_only['bark_interval_count'],0)
        self.assertEqual(private_only['display_ranges'],[])

    def test_variable_frame_rate_and_nonzero_origin_use_actual_spans(self):
        clip = inspected([1000, 1040, 1100, 1300, 1310, 1500])  # starts .00 .04 .10 .30 .31 .50
        gate = build_gate(clip, bark((.305, .32)), padding_seconds=.5)
        self.assertEqual(gate['display_ranges'], [[3, 5]])
        self.assertEqual(gate['detect_ranges'], [[0, 6]])

    def test_bark_shorter_than_a_frame_still_selects_its_frame(self):
        gate = build_gate(TEN_FPS, bark((1.12, 1.13)), padding_seconds=.5)
        self.assertEqual(gate['display_ranges'], [[11, 12]])
        self.assertEqual(gate['detect_ranges'], [[6, 17]])

    def test_audio_states_without_barks_select_no_frames(self):
        for state, expected in (('no_barks', 'no_barks'), ('missing_audio', 'missing_audio'),
                                ('unavailable', 'unavailable')):
            with self.subTest(state=state):
                summary = bark() if state == 'no_barks' else bark(status=state)
                gate = build_gate(TEN_FPS, summary, padding_seconds=1)
                self.assertEqual(gate['status'], expected)
                self.assertEqual((gate['detect_ranges'], gate['display_ranges']), ([], []))
                self.assertEqual(gate['frame_count'], 30)

    def test_truncated_or_inconsistent_bark_lists_are_rejected(self):
        truncated = dict(bark((.1, .2)), events_truncated=True)
        miscounted = dict(bark((.1, .2)), bark_count=2)
        unordered = bark((.5, .6), (.1, .2))
        empty_span = bark((.5, .5))
        for summary in (truncated, miscounted, unordered, empty_span):
            with self.subTest(summary=summary), self.assertRaises(ValueError):
                build_gate(TEN_FPS, summary, padding_seconds=1)
        with self.assertRaises(ValueError):
            build_gate(dict(TEN_FPS, video_frame_count=29), bark((.1, .2)), padding_seconds=1)
        with self.assertRaises(ValueError):
            build_gate(TEN_FPS, bark((.1, .2)), padding_seconds=-1)

    def test_selection_merges_adjacent_frames_and_keeps_gaps(self):
        spans = [(Fraction(i, 10), Fraction(i + 1, 10)) for i in range(10)]
        self.assertEqual(select_frames(spans, [(Fraction(1, 10), Fraction(3, 10)), (Fraction(3, 10), Fraction(4, 10)),
                                               (Fraction(8, 10), Fraction(2))]), [[1, 4], [8, 10]])
        self.assertEqual(select_frames(spans, []), [])

    def test_unavailable_gate_never_selects(self):
        gate = unavailable_gate()
        self.assertEqual((gate['status'], gate['detect_ranges'], gate['frame_count']), ('unavailable', [], None))
        with self.assertRaises(ValueError):
            unavailable_gate('ready')


class GateLoadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / GATE_NAME

    def tearDown(self):
        self.temp.cleanup()

    def write(self, gate):
        self.path.write_text(json.dumps(gate), encoding='utf-8')
        return self.path

    def test_round_trip_membership_and_totals(self):
        gate = load_gate(self.write(build_gate(TEN_FPS, bark((.5, 1.)), padding_seconds=.5)), source_sha256=DIGEST)
        self.assertEqual((gate.status, gate.frame_count, gate.interval_count), ('ready', 30, 1))
        self.assertEqual(gate.detection_interval_count,1)
        self.assertEqual([index for index in range(30) if index in gate.display], [5, 6, 7, 8, 9])
        self.assertEqual([index for index in range(30) if index in gate.detect], list(range(15)))
        self.assertEqual((gate.detect.frame_total, gate.display.frame_total), (15, 5))
        self.assertNotIn(-1, gate.detect)
        unavailable = load_gate(self.write(unavailable_gate()))
        self.assertFalse(unavailable.detect or unavailable.display)
        private=load_gate(self.write(build_gate(TEN_FPS,bark((.5,1.5)),padding_seconds=0,
                                                display_bark=bark())))
        self.assertEqual((private.interval_count,private.detection_interval_count),(0,1))
        self.assertTrue(private.detect);self.assertFalse(private.display)

    def test_malformed_or_foreign_gates_are_rejected(self):
        valid = build_gate(TEN_FPS, bark((.5, 1.)), padding_seconds=.5)
        mutations = {
            'schema': {'schema_version': 'bark_gate_v0'},
            'status': {'status': 'assigned'},
            'overlap': {'detect_ranges': [[0, 10], [9, 15]]},
            'unordered': {'detect_ranges': [[10, 15], [0, 5]], 'display_ranges': []},
            'bounds': {'detect_ranges': [[0, 31]]},
            'empty_range': {'detect_ranges': [[3, 3]]},
            'bool_index': {'detect_ranges': [[False, 15]]},
            'float_index': {'detect_ranges': [[0, 15.0]]},
            'display_outside_detect': {'display_ranges': [[14, 16]]},
            'non_ready_selects': {'status': 'no_barks', 'bark_interval_count': 0},
            'count_type': {'frame_count': '30'},
            'digest': {'source_sha256': 'not-a-digest'},
            'missing_digest': {'source_sha256': None},
            'zero_intervals': {'bark_interval_count': 0,'detection_interval_count':0},
            'interval_count': {'bark_interval_count': -1},
            'detection_interval_count': {'detection_interval_count': -1},
        }
        for name, change in mutations.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_gate(self.write({**valid, **change}))
        with self.assertRaisesRegex(ValueError, 'another upload'):
            load_gate(self.write(valid), source_sha256='b' * 64)
        with self.assertRaises(ValueError):
            load_gate(self.write({**valid, 'frame_count': None}))
        self.path.write_bytes(b' ' * (MAX_GATE_BYTES + 1))
        with self.assertRaises(ValueError):
            load_gate(self.path)
        with self.assertRaises(ValueError):
            load_gate(Path(self.temp.name) / 'missing.json')

    def test_symlinked_gate_is_rejected(self):
        target = self.write(unavailable_gate())
        link = Path(self.temp.name) / 'link.json'
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest('Symlink creation unavailable on this host')
        with self.assertRaises(ValueError):
            load_gate(link)

    def test_frame_ranges_containment(self):
        outer = FrameRanges([[0, 10], [20, 30]], 30)
        self.assertTrue(FrameRanges([[2, 5], [20, 21]], 30).within(outer))
        self.assertFalse(FrameRanges([[8, 12]], 30).within(outer))
        self.assertTrue(FrameRanges([], 30).within(FrameRanges([], 30)))


if __name__ == '__main__':
    unittest.main()
