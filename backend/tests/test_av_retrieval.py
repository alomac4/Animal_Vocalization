import unittest
from backend.audio_visual.retrieval import rank_retrieval


def row(key, identity, value):
    return {'item_id': key, 'identity_id': identity, 'content_sha256': key, 'value': value}


class RetrievalTests(unittest.TestCase):
    def test_rank_and_average_precision_with_multiple_positive_views(self):
        gallery = [row('a', 'animal_a', 3), row('b', 'animal_b', 2), row('c', 'animal_a', 1)]
        result = rank_retrieval(gallery, [row('q', 'animal_a', 0)], lambda q, g: g['value'])
        self.assertEqual(result['rank_1'], 1)
        self.assertAlmostEqual(result['mean_average_precision'], (1 + 2/3)/2)

    def test_unknown_queries_not_forced_and_content_leakage_rejected(self):
        result = rank_retrieval([row('a', 'animal_a', 1)], [row('q', 'unknown', 1)], lambda q, g: 1)
        self.assertIsNone(result['rank_1'])
        self.assertEqual(result['excluded_unknown_query_ids'], ['q'])
        with self.assertRaises(ValueError):
            rank_retrieval([row('a', 'animal_a', 1)], [row('a', 'animal_a', 1)], lambda q, g: 1)
        with self.assertRaises(ValueError):
            rank_retrieval([row('a', 'animal_a', 1)], [row('q', 'animal_a', 1)], lambda q, g: float('nan'))


if __name__ == '__main__':
    unittest.main()
