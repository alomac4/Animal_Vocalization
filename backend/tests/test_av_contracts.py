import unittest
from dataclasses import replace
from fractions import Fraction

from backend.audio_visual.contracts import (
    AudioClock, Event, VideoFrame, intersecting_frames, validate_events,
)


class ClockTests(unittest.TestCase):
    def test_rates_channels_rounding_and_clamping(self):
        for rate in (44100, 48000):
            for channels in (1, 2):
                clock = AudioClock(rate, rate, channels)
                self.assertEqual(clock.bounds(Fraction(1, rate * 2), Fraction(3, rate * 2)), (0, 2))
                self.assertEqual(clock.bounds(-1, 2), (0, rate))
                self.assertEqual(clock.bounds(2, 3), (rate, rate))

    def test_invalid_clocks_intervals(self):
        for args in ((True, 10, 1), (0, 10, 1), (48000, -1, 1), (48000, 10, 0)):
            with self.assertRaises(ValueError):
                AudioClock(*args)
        clock = AudioClock(48000, 48000, 1)
        for start, end in ((1, 1), (2, 1), (0, float('nan')), (0, float('inf'))):
            with self.assertRaises(ValueError):
                clock.bounds(start, end)

    def test_vfr_nonzero_start_offset_and_half_open(self):
        clock = AudioClock(100, 100, 2, Fraction(2))
        frames = [VideoFrame(0, 20, Fraction(1, 10), Fraction(1, 10)),
                  VideoFrame(1, 21, Fraction(1, 10), Fraction(3, 10)),
                  VideoFrame(2, 24, Fraction(1, 10), Fraction(1, 10))]
        self.assertEqual(intersecting_frames(clock, 10, 40, frames), [1])
        self.assertEqual(intersecting_frames(clock, 10, 40, frames, Fraction(1, 10)), [1, 2])
        with self.assertRaises(ValueError):
            intersecting_frames(clock, 0, 100, list(reversed(frames)))

    def test_missing_video_and_empty_audio(self):
        self.assertEqual(intersecting_frames(AudioClock(100, 100, 1), 0, 1, []), [])
        with self.assertRaises(ValueError):
            intersecting_frames(AudioClock(100, 0, 1), 0, 1, [])


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.clock = AudioClock(48000, 48000, 1)
        self.event = Event('rec', 'a', 0, 100, 48000, {'dog': .7, 'bird': .6})

    def check(self, events):
        validate_events(events, 'rec', self.clock)

    def test_overlap_and_forward_references(self):
        self.check([replace(self.event, evidence_ids=('b',)), replace(self.event, event_id='b')])

    def test_malformed_events(self):
        for change in ({'start_sample': True}, {'end_sample': 48001}, {'sample_rate': 16000},
                       {'recording_id': 'other'}, {'event_score': float('nan')},
                       {'category_scores': {'dog': 1.1}}, {'category_scores': {'dog': True}},
                       {'identity_status': 'known'}, {'assigned_profile_id': 'pet'},
                       {'attribution_status': 'assigned'}, {'schema_version': '2'},
                       {'evidence_ids': ('missing',)}, {'evidence_ids': ('a',)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check([replace(self.event, **change)])
        with self.assertRaises(ValueError):
            self.check([self.event, self.event])
        with self.assertRaises(ValueError):
            self.check([replace(self.event, evidence_ids=('b',)),
                        replace(self.event, event_id='b', evidence_ids=('a',))])

    def test_long_dependency_chain(self):
        self.check([replace(self.event, event_id=str(i), evidence_ids=(str(i-1),) if i else ())
                    for i in range(2000)])


if __name__ == '__main__':
    unittest.main()
