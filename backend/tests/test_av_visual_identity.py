"""Association invariants over geometry/feature fixtures, not measured ReID accuracy."""
from copy import deepcopy
from dataclasses import replace
import json
import math
import unittest

from backend.audio_visual.visual_identity import (
    AssociationPolicy, CannotLinkGroups, EmbeddingSpec, Feature, Observation,
    Scope, Tracklet, associate_tracklets, display_id_mapping,
)


SCOPE = Scope('recording-a', 'visual-run-a')
SPEC = EmbeddingSpec('encoder-test-fixture-v1', 'original-crop-v1', 2)
POLICY = AssociationPolicy(min_crop_width=10, min_crop_height=10, min_sharpness=20,
    min_gallery_views=2, max_gallery_overlap_iou=.2, min_cosine_similarity=.8,
    runner_up_margin=.05, max_gap_seconds=10, short_gap_seconds=.5,
    max_short_gap_displacement=2)


def tracklet(key, start, *, values=(1.0, 0.0), box=(0, 0, 20, 20), spec=SPEC,
             scope=SCOPE, breed_hint=None, category='dog'):
    observations = tuple(Observation(frame_index=frame, presentation_seconds=f'{frame}/10',
        detection_id=f'{key}-det-{frame}', box=box, feature=Feature(values, spec),
        sharpness=100, occluded=False, overlapping=False, animal_detected=True)
        for frame in (start, start + 1))
    return Tracklet(scope, key, observations, category, breed_hint)


def mapping(rows, **kwargs):
    return associate_tracklets(rows, POLICY, **kwargs)['tracklet_to_visual_identity']


class AssociationTests(unittest.TestCase):
    def test_pose_views_link_without_using_breed_votes(self):
        before = tracklet('before', 0, breed_hint='pug')
        after = tracklet('after', 20, values=(.9, .2), breed_hint='beagle')
        before = replace(before, observations=(before.observations[0],
            replace(before.observations[1], feature=Feature((.9, .1), SPEC))))
        result = associate_tracklets([before, after], POLICY)
        self.assertEqual(len(set(result['tracklet_to_visual_identity'].values())), 1)
        self.assertEqual(result['links'][0]['status'], 'linked_hypothesis')
        self.assertEqual(result['score_semantics'], 'cosine_similarity_not_identity_probability')
        self.assertEqual(result['scope'], {'recording_id': SCOPE.recording_id, 'run_id': SCOPE.run_id})
        self.assertEqual(result, associate_tracklets([after, before], POLICY))
        json.dumps(result, allow_nan=False)

    def test_simultaneously_observed_animals_never_merge(self):
        a = tracklet('a', 0)
        b = tracklet('b', 0, box=(100, 0, 120, 20))
        result = associate_tracklets([a, b], POLICY)
        self.assertEqual(len(set(result['tracklet_to_visual_identity'].values())), 2)
        self.assertEqual(result['cannot_links'], [['a', 'b']])
        self.assertTrue(all(row['status'] == 'usable' for row in result['gallery_quality'].values()))

    def test_transitive_merge_cannot_hide_a_simultaneous_contradiction(self):
        a, b, c = tracklet('a', 0), tracklet('b', 20), tracklet('c', 0)
        graph = CannotLinkGroups([a, b, c])
        self.assertTrue(graph.merge('a', 'b'))
        self.assertFalse(graph.merge('b', 'c'))
        self.assertNotEqual(graph.root('a'), graph.root('c'))
        self.assertEqual(graph.root('a'), graph.root('b'))
        # Explicit constraints survive the same transitive union operation.
        graph = CannotLinkGroups([a, b, tracklet('c', 40)], [('a', 'c')])
        self.assertTrue(graph.merge('a', 'b'))
        self.assertFalse(graph.merge('b', 'c'))

    def test_ambiguous_forward_and_reverse_runners_up_abstain(self):
        a = tracklet('a', 0)
        b = tracklet('b', 20)
        c = tracklet('c', 20, values=(.999, .001), box=(100, 0, 120, 20))
        result = associate_tracklets([a, b, c], POLICY)
        self.assertEqual(result['links'], [])
        self.assertIn('ambiguous_runner_up', {row['reason'] for row in result['rejected_links']})
        result = associate_tracklets([a, tracklet('b', 0, box=(100, 0, 120, 20)),
                                      tracklet('c', 20)], POLICY)
        self.assertEqual(result['links'], [])
        self.assertEqual(len(set(result['tracklet_to_visual_identity'].values())), 3)

    def test_near_runner_up_below_acceptance_threshold_still_counts(self):
        first = tracklet('a', 0)
        best = tracklet('best', 20, values=(.91, math.sqrt(1 - .91 ** 2)))
        runner = tracklet('runner', 20, values=(.89, math.sqrt(1 - .89 ** 2)), box=(100, 0, 120, 20))
        result = associate_tracklets([first, best, runner], replace(POLICY, min_cosine_similarity=.9))
        self.assertEqual(result['links'], [])
        self.assertIn('ambiguous_runner_up', {row['reason'] for row in result['rejected_links']})

    def test_short_position_gate_long_reconnect_and_gap_limit(self):
        first = tracklet('a', 0)
        near_time = tracklet('b', 2, box=(500, 0, 520, 20))
        self.assertEqual(len(set(mapping([first, near_time]).values())), 2)
        long_exit = tracklet('b', 20, box=(500, 0, 520, 20))
        self.assertEqual(len(set(mapping([first, long_exit]).values())), 1)
        too_late = tracklet('b', 200)
        self.assertEqual(len(set(mapping([first, too_late]).values())), 2)
        wrong_feature = tracklet('b', 20, values=(0.0, 1.0))
        self.assertEqual(len(set(mapping([first, wrong_feature]).values())), 2)

    def test_embedding_provenance_dimension_and_category_mismatch(self):
        first = tracklet('a', 0)
        for spec, values in ((replace(SPEC, encoder_version='stale-v2'), (1., 0.)),
                             (replace(SPEC, preprocessing_version='enhanced-v2'), (1., 0.)),
                             (replace(SPEC, dimension=3), (1., 0., 0.))):
            with self.subTest(spec=spec):
                result = associate_tracklets([first, tracklet('b', 20, spec=spec, values=values)], POLICY)
                self.assertEqual(result['links'], [])
                self.assertIn('incompatible_embedding_specs', {row['reason'] for row in result['rejected_links']})
        cat = tracklet('cat', 20, category='cat')
        self.assertEqual(len(set(mapping([first, cat]).values())), 2)
        with self.assertRaises(ValueError):
            Feature((1., 0.), replace(SPEC, dimension=3))
        with self.assertRaises(ValueError):
            Feature((float('nan'), 0.), SPEC)
        with self.assertRaises(ValueError):
            Feature((True, 0.), SPEC)

    def test_mixed_versions_within_tracklet_and_zero_vectors_abstain(self):
        first = tracklet('a', 0)
        mixed = replace(first, observations=(first.observations[0],
            replace(first.observations[1], feature=Feature((1., 0.), replace(SPEC, encoder_version='v2')))))
        result = associate_tracklets([mixed, tracklet('b', 20)], POLICY)
        self.assertEqual(result['gallery_quality']['a']['status'], 'incompatible_embedding_specs')
        self.assertEqual(result['links'], [])
        zeros = tracklet('a', 0, values=(0., 0.))
        self.assertEqual(len(set(mapping([zeros, tracklet('b', 20)]).values())), 2)

    def test_low_quality_or_false_object_views_cannot_form_galleries(self):
        changes = [({'box': (0, 0, 2, 2)}, 'tiny_crop'), ({'sharpness': 0}, 'missing_or_blurred_crop'),
                   ({'sharpness': None}, 'missing_or_blurred_crop'), ({'occluded': True}, 'occluded_or_unknown'),
                   ({'occluded': None}, 'occluded_or_unknown'), ({'overlapping': True}, 'overlap_or_unknown'),
                   ({'animal_detected': False}, 'animal_unconfirmed'), ({'original_crop': False}, 'enhanced_crop'),
                   ({'duplicate_detection': True}, 'duplicate_detection'), ({'feature': None}, 'missing_or_zero_embedding')]
        for change, reason in changes:
            with self.subTest(change=change):
                first = tracklet('a', 0)
                first = replace(first, observations=tuple(replace(obs, **change) for obs in first.observations))
                result = associate_tracklets([first, tracklet('b', 20)], POLICY)
                self.assertEqual(result['links'], [])
                self.assertEqual(result['gallery_quality']['a']['accepted_view_count'], 0)
                self.assertIn(reason, result['gallery_quality']['a']['rejected_views'][0]['reasons'])

    def test_detected_overlap_and_duplicate_ownership(self):
        a, b = tracklet('a', 0), tracklet('b', 0)
        result = associate_tracklets([a, b], POLICY)
        self.assertEqual(result['gallery_quality']['a']['accepted_view_count'], 0)
        self.assertEqual(result['gallery_quality']['b']['accepted_view_count'], 0)
        duplicated = replace(b, observations=tuple(replace(obs, detection_id=a.observations[i].detection_id)
                                                   for i, obs in enumerate(b.observations)))
        with self.assertRaisesRegex(ValueError, 'Duplicate detection ownership'):
            associate_tracklets([a, duplicated], POLICY)
        with self.assertRaises(ValueError):
            replace(a, observations=(a.observations[0], a.observations[0]))

    def test_scope_and_original_frame_clock_must_be_consistent(self):
        a = tracklet('a', 0)
        for other_scope in (replace(SCOPE, recording_id='another-recording'), replace(SCOPE, run_id='another-run')):
            with self.subTest(scope=other_scope), self.assertRaises(ValueError):
                associate_tracklets([a, tracklet('b', 20, scope=other_scope)], POLICY)
            with self.assertRaises(ValueError):
                CannotLinkGroups([a, tracklet('b', 20, scope=other_scope)])
        b = tracklet('b', 0)
        b = replace(b, observations=tuple(replace(obs, presentation_seconds=obs.presentation_seconds + 1)
                                         for obs in b.observations))
        with self.assertRaisesRegex(ValueError, 'inconsistent presentation clocks'):
            associate_tracklets([a, b], POLICY)
        with self.assertRaises(ValueError):
            associate_tracklets([a, a], POLICY)

    def test_display_renumbering_preserves_all_identity_spaces(self):
        result = associate_tracklets([tracklet('a', 0), tracklet('b', 0, box=(100, 0, 120, 20))], POLICY)
        original = deepcopy(result)
        first = display_id_mapping(result)
        second = display_id_mapping(result, identity_order=list(reversed(first)))
        self.assertNotEqual(first, second)
        self.assertEqual(result, original)
        self.assertEqual(set(first), set(result['tracklet_to_visual_identity'].values()))
        with self.assertRaises(ValueError):
            display_id_mapping(result, identity_order=[])
        other_run = associate_tracklets([tracklet('a', 0, scope=replace(SCOPE, run_id='different-run'))], POLICY)
        self.assertNotEqual(result['tracklet_to_visual_identity']['a'], other_run['tracklet_to_visual_identity']['a'])

    def test_empty_and_bounded_inputs_no_fixed_animal_count(self):
        result = associate_tracklets([], POLICY)
        self.assertEqual(result['tracklet_to_visual_identity'], {})
        self.assertEqual(result['visual_identities'], [])
        self.assertEqual(display_id_mapping(result), {})
        with self.assertRaises(ValueError):
            associate_tracklets([tracklet('a', 0), tracklet('b', 20)], replace(POLICY, max_tracklets=1))
        with self.assertRaises(ValueError):
            associate_tracklets([tracklet('a', 0)], replace(POLICY, max_observations_per_tracklet=1))
        with self.assertRaises(ValueError):
            replace(POLICY, runner_up_margin=0)
        with self.assertRaises(ValueError):
            associate_tracklets([tracklet('a', 0)], POLICY, explicit_cannot_links=[('a', 'missing')])


if __name__ == '__main__':
    unittest.main()
