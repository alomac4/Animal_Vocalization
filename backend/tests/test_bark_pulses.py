"""Opt-in pulse-locked motion hypotheses: options, rule, publisher binding, duration gate."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from backend.audio_visual.bark_attribution import (MAX_MATCHING_SECONDS, MAX_PULSE_MATCHING_SECONDS,
                                                   matching_duration_limit, validate_matches)
from backend.audio_visual.bark_matching import empty
from backend.audio_visual.bark_pulses import (attribute_pulses, box_motion, interval_suggestion,
                                              pulse_options, pulse_response)
from backend.audio_visual.bark_visual import read_observations, write_observations

FPS = 25


def series(pulse_frames, frames=250, jump=6.0, seed=0):
    """Noisy motion with a jump at the given frames (one dog)."""
    rng = np.random.default_rng(seed)
    values = rng.normal(0, 1, frames)
    for f in pulse_frames:
        values[f - 1:f + 2] += jump
    return {f: float(v) for f, v in enumerate(values)}


class OptionTests(unittest.TestCase):
    def test_disabled_by_default_and_enabling_needs_pinned_checkpoint(self):
        self.assertFalse(pulse_options(None)['enabled'])
        with self.assertRaises(ValueError):
            pulse_options(dict(enabled=True))
        data = pulse_options(dict(enabled=True, checkpoint='x.pt', checkpoint_sha256='a' * 64))
        self.assertEqual(data['response_threshold'], 1.0)
        for bad in (dict(unknown=1), dict(enabled='yes'), dict(pool_seconds=-1),
                    dict(response_threshold=float('nan')), dict(analysis_width=10)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pulse_options(bad)


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.times = {f: f / FPS for f in range(250)}
        self.options = pulse_options(None)

    def test_dog_moving_at_pulses_is_suggested_and_other_is_not(self):
        pulses = [2.0, 2.4, 2.8, 6.0, 6.5]
        barker = series([round(t * FPS) for t in pulses], seed=1)
        quiet = series([], seed=2)
        result = attribute_pulses(pulses, {1: barker, 2: quiet}, self.times, self.options)
        self.assertEqual([r['suggested_dog_id'] for r in result], [1] * 5)
        self.assertEqual(interval_suggestion(result), (1, 1.0))

    def test_motion_away_from_pulses_or_two_equal_dogs_stay_unknown(self):
        pulses = [2.0, 4.0]
        off = series([round(t * FPS) + 10 for t in pulses], seed=3)
        result = attribute_pulses(pulses, {1: off}, self.times, self.options)
        self.assertEqual([r['suggested_dog_id'] for r in result], [None, None])
        both = [series([50, 100], seed=4), series([50, 100], seed=4)]
        result = attribute_pulses(pulses, {1: both[0], 2: both[1]}, self.times, self.options)
        self.assertEqual([r['suggested_dog_id'] for r in result], [None, None])

    def test_missing_context_gives_no_response(self):
        sparse = {f: 1.0 for f in range(48, 53)}
        self.assertIsNone(pulse_response(sparse, self.times, 2.0))

    def test_interval_needs_two_agreeing_pulses(self):
        rows = [dict(suggested_dog_id=1), dict(suggested_dog_id=None)]
        self.assertEqual(interval_suggestion(rows)[0], None)
        rows = [dict(suggested_dog_id=1), dict(suggested_dog_id=2), dict(suggested_dog_id=1)]
        self.assertEqual(interval_suggestion(rows)[0], None)
        rows = [dict(suggested_dog_id=1)] * 4 + [dict(suggested_dog_id=2)]
        self.assertEqual(interval_suggestion(rows), (1, .8))

    def test_box_motion_subtracts_surrounding_ring(self):
        diff = np.full((100, 100), 5.0, dtype=np.float32)
        self.assertAlmostEqual(box_motion(diff, [40, 40, 60, 60], 1.0), 0.0)
        diff[40:50, 40:60] = 15.0
        self.assertGreater(box_motion(diff, [40, 40, 60, 60], 1.0), 5.0)
        self.assertIsNone(box_motion(diff, [0, 0, 1, 1], 1.0))


class PublisherBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); root = Path(self.temp.name)
        self.inspected = dict(source_sha256='a' * 64, video_frame_count=4,
                              video_pts=[dict(index=i, pts=i, time_base='1/10', duration='1/10') for i in range(4)])
        spool = root / 'spool.jsonl'
        spool.write_text(''.join(json.dumps(dict(frame=i, detections=[dict(track_id=7, box=[1, 1, 20, 20], confidence=.8)]))
                                 + '\n' for i in range(4)))
        self.path = root / 'bark.visual.jsonl'
        write_observations(spool, self.path, {7: dict(identity_id=50, breed=dict(name='husky', votes=4, known_votes=4))},
                           source_sha256='a' * 64, frame_count=4, width=32, height=32)
        header, _, _, digest = read_observations(self.path, self.inspected)
        self.bark = dict(events=[dict(start_seconds=0., end_seconds=.4)])
        pulses = [dict(time_seconds=.1, suggested_dog_id=1, response=2.5),
                  dict(time_seconds=.25, suggested_dog_id=1, response=1.7)]
        self.value = dict(schema_version='bark_matching_v1', status='ready', source_sha256='a' * 64,
                          visual_sha256=digest, visual_run_id=header['run_id'], profile_scope='this_video_only',
                          automatic_enrollment_enabled=False, physical_alignment_verified=False,
                          calibration_status='uncalibrated',
                          events=[dict(start_seconds=0., end_seconds=.4,
                                       **dict(empty('uncalibrated_pulse_motion_hypothesis'), suggested_dog_id=1,
                                              method='pulse_motion', pulses=pulses, pulse_agreement=1.0))])
        self.stats = [dict(dog_id=1, breed='husky')]

    def tearDown(self):
        self.temp.cleanup()

    def test_pulse_hypothesis_is_published_with_its_pulses(self):
        clean = validate_matches(self.value, self.bark, self.inspected, self.path, self.stats)
        self.assertEqual(clean[0]['method'], 'pulse_motion')
        self.assertEqual([p['suggested_dog_id'] for p in clean[0]['pulses']], [1, 1])
        self.assertEqual(clean[0]['pulse_agreement'], 1.0)

    def test_unbound_pulses_are_rejected(self):
        mutations = [
            lambda e: e['pulses'][0].update(time_seconds=.5),            # outside its interval
            lambda e: e['pulses'][0].update(suggested_dog_id=2),         # unknown/invisible dog
            lambda e: e['pulses'][0].update(response=float('nan')),
            lambda e: e['pulses'][0].update(suggested_dog_id=None),      # response without dog
            lambda e: e['pulses'][0].update(extra=1),
            lambda e: e.update(pulse_agreement=1.5),
            lambda e: e.update(pulses=[], pulse_agreement=1.0),
            lambda e: e.pop('pulses'),
        ]
        for mutate in mutations:
            invalid = deepcopy(self.value); mutate(invalid['events'][0])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                validate_matches(invalid, self.bark, self.inspected, self.path, self.stats)

    def test_unknown_pulses_without_interval_hint_are_allowed(self):
        value = deepcopy(self.value); event = value['events'][0]
        event.update(empty('mouth_window_exceeded'), pulses=[dict(time_seconds=.1, suggested_dog_id=None, response=None)],
                     pulse_agreement=0.)
        clean = validate_matches(value, self.bark, self.inspected, self.path, self.stats)
        self.assertIsNone(clean[0]['suggested_dog_id'])


class DurationGateTests(unittest.TestCase):
    def test_longer_matching_only_with_explicit_pulse_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            self.assertEqual(matching_duration_limit(path), MAX_MATCHING_SECONDS)
            path.write_text(json.dumps(dict(bark_matching=dict(enabled=True))))
            self.assertEqual(matching_duration_limit(path), MAX_MATCHING_SECONDS)
            path.write_text(json.dumps(dict(bark_matching=dict(enabled=False, pulse_motion=dict(enabled=True)))))
            self.assertEqual(matching_duration_limit(path), MAX_MATCHING_SECONDS)
            path.write_text(json.dumps(dict(bark_matching=dict(enabled=True, pulse_motion=dict(enabled=True)))))
            self.assertEqual(matching_duration_limit(path), MAX_PULSE_MATCHING_SECONDS)
            path.write_text('not json')
            self.assertEqual(matching_duration_limit(path), MAX_MATCHING_SECONDS)


if __name__ == '__main__':
    unittest.main()
