from dataclasses import replace
from fractions import Fraction
import unittest

from backend.audio_visual.candidates import extract_candidates
from backend.audio_visual.contracts import AudioClock, Event, VideoFrame
from backend.audio_visual.visual_identity import Observation, Scope, Tracklet


CLOCK = AudioClock(1000, 2000, 1, Fraction(2))
FRAMES = [VideoFrame(0, 20, '1/10', '.1'), VideoFrame(1, 21, '1/10', '.3'),
          VideoFrame(2, 24, '1/10', '.1'), VideoFrame(3, 25, '1/10', '.5')]
EVENT = Event('recording', 'event', 100, 400, 1000, {'dog': .8})


def track(key='track_a', *, category='dog', indices=(0,1,2,3), **changes):
    observations = tuple(Observation(i, FRAMES[i].start, f'{key}_det_{i}', (0,0,30,30), **changes) for i in indices)
    return Tracklet(Scope('recording', 'visual_run'), key, observations, category)


class CandidateTests(unittest.TestCase):
    def extract(self, tracks, **kwargs):
        return extract_candidates(EVENT, CLOCK, FRAMES, tracks, **kwargs)

    def test_single_visible_animal_does_not_acquire_sound_ownership(self):
        result = self.extract([track()], offset_seconds=0, category='dog')
        self.assertEqual(len(result['candidate_scores']), 1)
        self.assertEqual(result['attribution_status'], 'abstained')
        self.assertIsNone(result['attribution_score'])
        self.assertIsNone(result['assigned_profile_id'])
        candidate = result['candidate_scores'][0]
        self.assertIsNone(candidate['score'])
        self.assertEqual(candidate['observed_overlap_fraction'], 1)
        self.assertEqual(candidate['missing_crop_views'], 4)
        self.assertEqual(len({r['original_video_frame_index'] for r in candidate['crops']}), 4)

    def test_alignment_missing_never_becomes_implicit_zero(self):
        result = self.extract([track()])
        self.assertEqual(result['candidate_scores'], [])
        self.assertEqual(result['alignment_status'], 'unverified')
        self.assertEqual(result['source_visibility'], 'unknown')

    def test_vfr_half_open_offset_context_and_categories(self):
        # Event2.1..2.4 overlaps only frame1; frame2 begins at the excluded end.
        result = self.extract([track(indices=(2,)), track('bird', category='bird')],
                              offset_seconds=0, category='dog')
        self.assertEqual(result['candidate_scores'], [])
        shifted = self.extract([track(indices=(2,))], offset_seconds='.1', category='dog')
        self.assertEqual(len(shifted['candidate_scores']), 1)
        self.assertAlmostEqual(shifted['candidate_scores'][0]['observed_overlap_fraction'], 1/3)
        zero = self.extract([], offset_seconds=0)
        self.assertEqual(zero['source_visibility'], 'unknown')

    def test_missing_mouth_and_occlusion_are_not_silence(self):
        candidate = self.extract([track(occluded=True)], offset_seconds=0)['candidate_scores'][0]
        self.assertTrue(all(c['occluded'] for c in candidate['crops']))
        self.assertTrue(all(not c['mouth_evidence_available'] for c in candidate['crops']))
        self.assertEqual(candidate['active_vocalizer_evidence'], 'not_evaluated')
        self.assertEqual(self.extract([track(animal_detected=False)], offset_seconds=0)['candidate_scores'], [])

    def test_visual_hypothesis_cannot_merge_simultaneous_candidates(self):
        with self.assertRaisesRegex(ValueError, 'simultaneous'):
            self.extract([track(), track('track_b')], offset_seconds=0,
                         visual_identity_map={'track_a': 'visual_a', 'track_b': 'visual_a'})

    def test_scope_clock_ownership_and_display_namespace_rejected(self):
        for item in (replace(track(), scope=Scope('different', 'visual_run')),
                     replace(track(), observations=(replace(track().observations[0], presentation_seconds=Fraction(0)),))):
            with self.assertRaises(ValueError):
                self.extract([item], offset_seconds=0)
        with self.assertRaises(ValueError):
            self.extract([track(), track()], offset_seconds=0)
        with self.assertRaises(ValueError):
            self.extract([track()], offset_seconds=0, visual_identity_map={'Dog #1':'profile_a'})
        result = self.extract([track()], offset_seconds=0, visual_identity_map={'track_a':'visual_hypothesis'})
        self.assertEqual(result['candidate_scores'][0]['visual_identity_id'], 'visual_hypothesis')
        self.assertIsNone(result['assigned_profile_id'])


if __name__ == '__main__':
    unittest.main()
