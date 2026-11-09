from pathlib import Path
import unittest
from backend.audio_visual.categories import class_map
from backend.audio_visual.dog_bark import dog_bark_hierarchy


class DogBarkTests(unittest.TestCase):
    def setUp(self):
        self.classes = class_map(Path(__file__).resolve().parents[1] / 'audio_visual/vendor/panns/class_labels_indices.csv')
        self.indices = {row['mid']: i for i, row in enumerate(self.classes)}

    def score(self, values, classes=None):
        classes = classes or self.classes
        indices = {row['mid']: i for i, row in enumerate(classes)}
        scores = [0.0]*len(classes)
        for mid, value in values.items(): scores[indices[mid]] = value
        return dog_bark_hierarchy(scores, classes)

    def test_dog_parent_or_growl_is_not_a_bark(self):
        for mid in ('/m/0bt9lr', '/m/0ghcn6', '/m/07qf0zm', '/t/dd00136', '/m/07r_k2n'):
            row = self.score({mid: .9})
            self.assertTrue(row['dog_branch_eligible'])
            self.assertFalse(row['bark_candidate'])

    def test_explicit_bark_survives_low_parent(self):
        row = self.score({'/m/05tny_': .8})
        self.assertEqual(row['dog_parent_score'], 0)
        self.assertTrue(row['bark_candidate'])
        self.assertIsNone(row['assigned_profile_id'])
        self.assertFalse(row['automatic_enrollment_enabled'])

    def test_other_species_are_nonexclusive(self):
        row = self.score({'/m/05tny_': .7, '/m/07qrkrw': .9, '/m/020bb7': .8})
        self.assertEqual(row['candidate_species'], ['dog', 'cat', 'bird'])
        self.assertTrue(row['bark_candidate'])

    def test_general_animal_alone_does_not_invent_dog(self):
        row = self.score({'/m/0jbk': .95})
        self.assertEqual(row['candidate_species'], [])
        self.assertFalse(row['dog_branch_eligible'])

    def test_mid_mapping_handles_yamnet_class_order(self):
        classes = class_map(Path(__file__).resolve().parents[1] / 'audio_visual/vendor/yamnet/yamnet_class_map.csv')
        self.assertTrue(self.score({'/m/05tny_': .8}, classes)['bark_candidate'])

    def test_missing_classes_and_nonfinite_scores_fail(self):
        with self.assertRaises(ValueError): dog_bark_hierarchy([0.0], self.classes[:1])
        with self.assertRaises(ValueError): self.score({'/m/05tny_': float('nan')})
        scores = [0.0]*len(self.classes)
        for threshold in (True, 0, float('inf'), -.1):
            with self.assertRaises(ValueError): dog_bark_hierarchy(scores, self.classes, bark_threshold=threshold)


if __name__ == '__main__': unittest.main()
