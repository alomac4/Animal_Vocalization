"""The exhaustive five-family map is a compatibility hint, never identity."""
import copy
import json
from pathlib import Path
import unittest

from backend.audio_visual.breed_family_mapping import (
    AUDIO_FAMILIES,
    VisualBreedFamilyMapping,
    public_audio_breed_result,
)


ROOT = Path(__file__).resolve().parents[2]
MAPPING_PATH = ROOT / "configs" / "visual_to_dogspeak_families.v1.json"
CHECKPOINT_PATH = ROOT / "backend" / "assets" / "breed-full-best.pt"


class VisualBreedFamilyMappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = VisualBreedFamilyMapping.load(MAPPING_PATH)

    def test_all_checkpoint_classes_are_covered_once(self):
        self.assertEqual(
            self.mapping.summary(),
            {
                "mapping_version": "visual-130-to-dogspeak-5-v1",
                "class_count": 130,
                "by_audio_family": {
                    "chihuahua": 25,
                    "german shepherd": 55,
                    "husky": 12,
                    "pitbull": 27,
                    "shiba inu": 11,
                },
                "by_mapping_strength": {
                    "exact_reference": 4,
                    "fallback_heuristic": 41,
                    "family_heuristic": 85,
                },
                "coverage": "130_of_130_checkpoint_classes",
            },
        )
        self.assertEqual(tuple(AUDIO_FAMILIES), tuple(self.mapping.summary()["by_audio_family"]))

    def test_mapping_is_anchored_to_the_reviewed_checkpoint_without_loading_it(self):
        self.assertTrue(self.mapping.checkpoint_matches(CHECKPOINT_PATH))

    def test_exact_reference_breeds_use_model_spelling_and_never_assign_identity(self):
        expected = {
            "Shiba Dog": "shiba inu",
            "Siberian-husky": "husky",
            "German shepherd": "german shepherd",
            "Chihuahua": "chihuahua",
        }
        for label, family in expected.items():
            with self.subTest(label=label):
                result = self.mapping.resolve(label)
                self.assertEqual(result["status"], "available_prior")
                self.assertEqual(result["audio_family"], family)
                self.assertEqual(result["mapping_strength"], "exact_reference")
                self.assertEqual(result["score_kind"], "coarse_compatibility_family_not_breed_or_identity")
                self.assertFalse(result["source_confirmation_allowed"])
                self.assertIsNone(result["assigned_dog_id"])

    def test_observed_benchmark_spellings_resolve_to_compatibility_families(self):
        expected = {
            "Border collie": "german shepherd",
            "Eskimo dog": "husky",
            "Appenzeller": "german shepherd",
            "Blenheim spaniel": "chihuahua",
            "affenpinscher": "chihuahua",
            "Black sable": "german shepherd",
            "malamute": "husky",
            "wire-haired fox terrier": "pitbull",
            "dingo": "shiba inu",
            "Japanese spaniel": "chihuahua",
            "Pomeranian": "shiba inu",
        }
        for label, family in expected.items():
            with self.subTest(label=label):
                result = self.mapping.resolve(label, allow_fallback=True)
                self.assertEqual(result["audio_family"], family)

    def test_forced_fallback_is_visible_but_withheld_unless_explicitly_enabled(self):
        withheld = self.mapping.resolve("Labrador retriever")
        self.assertEqual(withheld["status"], "fallback_withheld")
        self.assertIsNone(withheld["audio_family"])
        self.assertEqual(withheld["suggested_audio_family"], "german shepherd")
        enabled = self.mapping.resolve("Labrador_retriever", class_id=121, allow_fallback=True)
        self.assertEqual(enabled["status"], "available_prior")
        self.assertEqual(enabled["audio_family"], "german shepherd")

    def test_unknown_or_class_id_mismatch_abstains(self):
        for label in ("unknown", "Mixed breed", "breed absent from checkpoint"):
            with self.subTest(label=label):
                self.assertEqual(self.mapping.resolve(label)["status"], "unmapped")
                self.assertIsNone(self.mapping.resolve(label)["audio_family"])
        mismatch = self.mapping.resolve("Siberian_husky", class_id=3)
        self.assertEqual(mismatch["status"], "class_id_label_mismatch")
        self.assertIsNone(mismatch["audio_family"])

    def test_result_shape_is_stable_for_reports(self):
        keys = {
            "status", "audio_family", "suggested_audio_family", "visual_class_id",
            "visual_label", "mapping_strength", "rationale", "mapping_version",
            "score_kind", "calibration_status", "source_confirmation_allowed",
            "assigned_dog_id",
        }
        for result in (
            self.mapping.resolve("Shiba_Dog"),
            self.mapping.resolve("Labrador_retriever"),
            self.mapping.resolve("unknown"),
        ):
            self.assertEqual(set(result), keys)

    def test_audio_ranking_is_bounded_uncalibrated_and_not_identity(self):
        result = public_audio_breed_result({
            "chihuahua": 0.1,
            "german shepherd": 0.2,
            "husky": 0.4,
            "pitbull": 0.2,
            "shiba inu": 0.1,
        })
        self.assertEqual(result["top_label"], "husky")
        self.assertEqual([row["label"] for row in result["ranking"]],
                         ["husky", "german shepherd", "pitbull", "chihuahua", "shiba inu"])
        self.assertTrue(result["experimental"])
        self.assertEqual(result["calibration_status"], "uncalibrated")
        self.assertEqual(result["identity_status"], "not_identity")
        self.assertFalse(result["source_confirmation_allowed"])
        self.assertIsNone(result["assigned_dog_id"])

    def test_audio_ranking_rejects_partial_nonfinite_and_unnormalized_outputs(self):
        valid = {family: 0.2 for family in AUDIO_FAMILIES}
        invalid = [
            {key: value for key, value in valid.items() if key != "husky"},
            dict(valid, husky=float("nan")),
            {family: 0.1 for family in AUDIO_FAMILIES},
        ]
        for value in invalid:
            with self.assertRaises(ValueError):
                public_audio_breed_result(value)

    def test_validator_rejects_missing_classes_bad_vocab_and_false_exact_claims(self):
        raw = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        invalid = []
        missing = copy.deepcopy(raw)
        missing["classes"].pop()
        invalid.append(missing)
        vocabulary = copy.deepcopy(raw)
        vocabulary["audio_families"][0] = "small dog"
        invalid.append(vocabulary)
        false_exact = copy.deepcopy(raw)
        false_exact["classes"][1]["mapping_strength"] = "exact_reference"
        invalid.append(false_exact)
        for value in invalid:
            with self.assertRaises(ValueError):
                VisualBreedFamilyMapping.from_dict(value)


if __name__ == "__main__":
    unittest.main()
