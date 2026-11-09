"""Synthetic matrix values test fusion mathematics, not real breed acoustics."""
import unittest
from backend.audio_visual.breed_compatibility import BreedSemanticTable, breed_compatibility


def fixture():
    return {'version': 'synthetic-test-v1', 'provenance': 'Invented unit-test weights; not measured acoustic similarity',
            'evidence_kind': 'synthetic_fixture',
            'labels': ['golden_retriever', 'labrador_retriever', 'husky_type', 'siberian_husky', 'shiba_inu'],
            'aliases': {'Shiba Dog': 'shiba_inu'},
            'similarities': [{'left': 'golden_retriever', 'right': 'labrador_retriever', 'similarity': .8},
                             {'left': 'husky_type', 'right': 'siberian_husky', 'similarity': .7}]}


class BreedCompatibilityTests(unittest.TestCase):
    def test_graded_cross_breed_match_uses_both_distributions(self):
        result=breed_compatibility({'labrador_retriever':1}, {'golden_retriever':.6,'labrador_retriever':.4}, BreedSemanticTable.from_dict(fixture()))
        self.assertAlmostEqual(result['compatibility_given_supported_pairs'],.88)
        self.assertAlmostEqual(result['supported_pair_mass'],1)
        self.assertFalse(result['source_confirmation_allowed'])
        self.assertIsNone(result['assigned_dog_id'])

    def test_label_aliases_handle_classifier_spellings(self):
        result=breed_compatibility({'Shiba Inu':1},{'Shiba_Dog':1},BreedSemanticTable.from_dict(fixture()))
        self.assertEqual(result['compatibility_given_supported_pairs'],1)

    def test_coarse_audio_type_does_not_become_an_exact_breed_alias(self):
        result=breed_compatibility({'husky_type':1},{'siberian_husky':1},BreedSemanticTable.from_dict(fixture()))
        self.assertEqual(result['compatibility_given_supported_pairs'],.7)

    def test_unknown_mass_is_preserved_not_renormalized_away(self):
        result=breed_compatibility({'shiba_inu':.1,'mixed':.9},{'shiba_inu':.2},BreedSemanticTable.from_dict(fixture()))
        self.assertEqual(result['compatibility_given_supported_pairs'],1)
        self.assertAlmostEqual(result['supported_pair_mass'],.02)
        self.assertAlmostEqual(result['unresolved_pair_mass'],.98)

    def test_missing_matrix_cell_is_unavailable_not_disagreement(self):
        result=breed_compatibility({'shiba_inu':1},{'siberian_husky':1},BreedSemanticTable.from_dict(fixture()))
        self.assertIsNone(result['compatibility_given_supported_pairs'])
        self.assertEqual(result['status'],'unavailable')

    def test_two_same_breed_dogs_get_identical_hints_not_an_identity_decision(self):
        table=BreedSemanticTable.from_dict(fixture())
        left=breed_compatibility({'shiba_inu':1},{'shiba_inu':1},table)
        right=breed_compatibility({'shiba_inu':1},{'shiba_inu':1},table)
        self.assertEqual(left,right)
        self.assertFalse(left['trusted_enrollment_allowed'])

    def test_invalid_scores_duplicate_relations_and_ambiguous_aliases_rejected(self):
        for update in [{'aliases':{'unknown':'shiba_inu'}},
                       {'aliases':{'Shiba Inu':'golden_retriever'}},
                       {'similarities':[{'left':'shiba_inu','right':'shiba_inu','similarity':.9}]},
                       {'similarities':[{'left':'husky_type','right':'siberian_husky','similarity':float('nan')}]}]:
            with self.assertRaises(ValueError):BreedSemanticTable.from_dict({**fixture(),**update})
        table=BreedSemanticTable.from_dict(fixture())
        for evidence in [{'shiba_inu':2},{'shiba_inu':True},{'shiba_inu':.8,'husky_type':.8},{'0':1}]:
            with self.assertRaises(ValueError):breed_compatibility(evidence,{'shiba_inu':1},table)


if __name__=='__main__':unittest.main()
