import copy
import unittest
from backend.audio_visual.annotations import validate_annotations


def fixture():
    return {'schema_version': '1.0', 'protocol': 'unseen_individual',
        'recordings': [{'recording_id': 'r', 'source_sha256': 'a'*64,
            'session_id': 's', 'household_id': 'h', 'duplicate_group_id': 'd',
            'split': 'train', 'sample_rate': 1000, 'sample_frames': 2000}],
        'reviews': [{'recording_id': 'r', 'event_id': 'e', 'reviewer_id': 'human-a',
            'label_source': 'human_verified', 'start_sample': 100, 'end_sample': 500,
            'category': 'dog', 'call_type': 'bark', 'source_status': 'unresolvable',
            'vocalizer_ids': [], 'visibility': 'unknown', 'occluded': False, 'confidence': .5}]}


class AnnotationTests(unittest.TestCase):
    def test_unresolvable_is_valid_and_never_enrolls(self):
        doc = fixture()
        original = copy.deepcopy(doc)
        report = validate_annotations(doc)
        self.assertEqual(doc, original)
        self.assertEqual(report['events'], 1)
        self.assertFalse(report['trusted_enrollment_enabled'])
        self.assertFalse(report['perceptual_duplicates_checked'])

    def test_independent_reviews_preserve_disagreement_and_sample_units(self):
        doc = fixture()
        second = dict(doc['reviews'][0], reviewer_id='human-b', start_sample=150,
                      end_sample=600, source_status='resolved', vocalizer_ids=['animal-a'])
        doc['reviews'].append(second)
        row = validate_annotations(doc)['paired_review_comparisons'][0]
        self.assertEqual(row['onset_difference_seconds'], .05)
        self.assertEqual(row['offset_difference_seconds'], .1)
        self.assertFalse(row['source_status_agrees'])
        self.assertFalse(row['vocalizer_set_agrees'])

    def test_pseudo_and_model_fields_rejected(self):
        for source in ('acoustic', 'backtracked', 'av_pseudo', 'model'):
            doc = fixture(); doc['reviews'][0]['label_source'] = source
            with self.assertRaises(ValueError): validate_annotations(doc)
        doc = fixture(); doc['reviews'][0]['profile_id'] = 'prediction'
        with self.assertRaises(ValueError): validate_annotations(doc)

    def test_invalid_original_bounds_and_types(self):
        for key, value in [('start_sample', True), ('end_sample', 2001),
                           ('end_sample', 100), ('confidence', float('nan')),
                           ('confidence', True), ('occluded', 1)]:
            doc = fixture(); doc['reviews'][0][key] = value
            with self.assertRaises(ValueError): validate_annotations(doc)

    def test_resolved_and_unknown_sources_cannot_be_forced(self):
        for changes in ({'source_status': 'resolved'}, {'vocalizer_ids': ['animal-a']},
                        {'source_status': 'resolved', 'vocalizer_ids': ['a', 'a']},
                        {'source_status': 'negative'}):
            doc = fixture(); doc['reviews'][0].update(changes)
            with self.assertRaises(ValueError): validate_annotations(doc)
        doc = fixture(); doc['reviews'][0].update(source_status='negative', category='none', call_type='none')
        self.assertEqual(validate_annotations(doc)['events'], 1)

    def test_group_leakage_blocks_all_declared_duplicate_spaces(self):
        for field in ('source_sha256', 'session_id', 'household_id', 'duplicate_group_id'):
            doc = fixture()
            other = dict(doc['recordings'][0], recording_id='r2', source_sha256='b'*64,
                         session_id='s2', household_id='h2', duplicate_group_id='d2', split='test')
            other[field] = doc['recordings'][0][field]
            doc['recordings'].append(other)
            with self.assertRaises(ValueError): validate_annotations(doc)

    def test_duplicate_reviews_and_bounded_pairwise_work(self):
        doc = fixture(); doc['reviews'].append(copy.deepcopy(doc['reviews'][0]))
        with self.assertRaises(ValueError): validate_annotations(doc)
        doc = fixture()
        for i in range(8): doc['reviews'].append(dict(doc['reviews'][0], reviewer_id=f'reviewer-{i}'))
        with self.assertRaises(ValueError): validate_annotations(doc)

    def test_known_pet_shares_household_but_never_session_or_source(self):
        doc = fixture(); doc['protocol'] = 'known_pet'
        doc['recordings'].append(dict(doc['recordings'][0], recording_id='r2',
            source_sha256='b'*64, session_id='s2', duplicate_group_id='d2', split='test'))
        validate_annotations(doc)
        doc['recordings'][1]['session_id'] = 's'
        with self.assertRaises(ValueError): validate_annotations(doc)

    def test_unknown_recording_and_clock_rejected(self):
        doc = fixture(); doc['reviews'][0]['recording_id'] = 'missing'
        with self.assertRaises(ValueError): validate_annotations(doc)
        doc = fixture(); doc['recordings'][0]['sample_rate'] = 0
        with self.assertRaises(ValueError): validate_annotations(doc)


if __name__ == '__main__': unittest.main()
