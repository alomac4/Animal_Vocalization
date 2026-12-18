"""Reviewed visual-label to DogSpeak-family compatibility hints.

This module does not load either model.  It validates a versioned, explicit
mapping and returns a coarse compatibility family.  A family is not a breed
prediction, a vocalizer identity, or evidence that a visible dog made a sound.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re


AUDIO_FAMILIES = (
    "chihuahua",
    "german shepherd",
    "husky",
    "pitbull",
    "shiba inu",
)
MAPPING_STRENGTHS = frozenset(("exact_reference", "family_heuristic", "fallback_heuristic"))
UNKNOWN_LABELS = frozenset(
    ("unknown", "unknown_breed", "breed_unknown", "mixed", "mixed_breed", "crossbreed", "mutt")
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _label_key(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        raise ValueError("Expected a bounded visual breed label")
    key = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    if not key or not key[0].isalpha():
        raise ValueError("Expected a visual breed name, not a class index")
    return key


def public_audio_breed_result(weights):
    """Bound the five-way DogSpeak output for an experimental public report.

    The returned scores are a ranking only.  They are uncalibrated and cannot
    establish which visible dog barked or identify an individual dog.
    """
    if not isinstance(weights, dict) or set(weights) != set(AUDIO_FAMILIES):
        raise ValueError("Expected exactly the frozen five-breed audio vocabulary")
    clean = {}
    for family in AUDIO_FAMILIES:
        value = weights[family]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Expected finite audio breed scores in [0,1]")
        clean[family] = float(value)
    if not math.isclose(sum(clean.values()), 1.0, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("Expected a normalized five-way audio model output")
    order = {family: index for index, family in enumerate(AUDIO_FAMILIES)}
    ranking = sorted(clean.items(), key=lambda item: (-item[1], order[item[0]]))
    return {
        "status": "available_experimental",
        "experimental": True,
        "top_label": ranking[0][0],
        "ranking": [{"label": label, "score": round(score, 6)} for label, score in ranking],
        "model_vocabulary": "dogspeak_5_breed",
        "score_kind": "uncalibrated_softmax_not_identity",
        "calibration_status": "uncalibrated",
        "identity_status": "not_identity",
        "source_confirmation_allowed": False,
        "assigned_dog_id": None,
    }


@dataclass(frozen=True)
class BreedFamilyEntry:
    class_id: int
    visual_label: str
    audio_family: str
    mapping_strength: str
    rationale: str


@dataclass(frozen=True)
class VisualBreedFamilyMapping:
    version: str
    provenance: str
    visual_checkpoint_sha256: str
    entries: tuple
    rationale_codes: tuple

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a mapping object")
        version = data.get("version")
        provenance = data.get("provenance")
        if not isinstance(version, str) or not 1 <= len(version) <= 128:
            raise ValueError("A bounded mapping version is required")
        if not isinstance(provenance, str) or not 1 <= len(provenance) <= 4096:
            raise ValueError("Explicit mapping provenance is required")
        if data.get("audio_families") != list(AUDIO_FAMILIES):
            raise ValueError("The mapping must use the frozen DogSpeak five-family vocabulary")
        checkpoint = data.get("visual_checkpoint")
        if (not isinstance(checkpoint, dict) or type(checkpoint.get("class_count")) is not int
                or checkpoint["class_count"] != 130):
            raise ValueError("Expected the reviewed 130-class visual checkpoint metadata")
        digest = checkpoint.get("sha256")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("Expected a lowercase visual checkpoint SHA-256")
        rationales = data.get("rationale_codes")
        if (not isinstance(rationales, dict) or not rationales or len(rationales) > 32
                or any(not isinstance(key, str) or not 1 <= len(key) <= 64
                       or not isinstance(value, str) or not 1 <= len(value) <= 1024
                       for key, value in rationales.items())):
            raise ValueError("Expected bounded rationale-code definitions")
        raw_entries = data.get("classes")
        if not isinstance(raw_entries, list) or len(raw_entries) != checkpoint["class_count"]:
            raise ValueError("Every visual checkpoint class must have one explicit entry")
        entries = []
        exact_labels = {
            "shiba_dog": "shiba inu",
            "siberian_husky": "husky",
            "german_shepherd": "german shepherd",
            "chihuahua": "chihuahua",
        }
        seen_labels = set()
        for expected_id, item in enumerate(raw_entries):
            if (not isinstance(item, dict) or type(item.get("class_id")) is not int
                    or item["class_id"] != expected_id):
                raise ValueError("Visual class IDs must be unique, ordered, and contiguous")
            label = item.get("visual_label")
            key = _label_key(label)
            if key in UNKNOWN_LABELS or key in seen_labels:
                raise ValueError("Unknown or duplicate visual label")
            seen_labels.add(key)
            family = item.get("audio_family")
            strength = item.get("mapping_strength")
            rationale = item.get("rationale")
            if family not in AUDIO_FAMILIES or strength not in MAPPING_STRENGTHS:
                raise ValueError("Invalid audio family or mapping strength")
            if rationale not in rationales:
                raise ValueError("Every class must reference a documented rationale code")
            if strength == "exact_reference" and exact_labels.get(key) != family:
                raise ValueError("Only an actual DogSpeak reference breed may be marked exact")
            if strength != "exact_reference" and key in exact_labels:
                raise ValueError("Actual DogSpeak reference breeds must be marked exact")
            entries.append(BreedFamilyEntry(expected_id, label, family, strength, rationale))
        if {entry.audio_family for entry in entries} != set(AUDIO_FAMILIES):
            raise ValueError("All five DogSpeak families must be represented")
        return cls(version, provenance, digest, tuple(entries), tuple(sorted(rationales.items())))

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= 256 * 1024:
            raise ValueError("Expected a bounded regular mapping file")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("Invalid breed-family mapping file") from error
        return cls.from_dict(data)

    def summary(self):
        by_family = {family: 0 for family in AUDIO_FAMILIES}
        by_strength = {strength: 0 for strength in sorted(MAPPING_STRENGTHS)}
        for entry in self.entries:
            by_family[entry.audio_family] += 1
            by_strength[entry.mapping_strength] += 1
        return {
            "mapping_version": self.version,
            "class_count": len(self.entries),
            "by_audio_family": by_family,
            "by_mapping_strength": by_strength,
            "coverage": "130_of_130_checkpoint_classes",
        }

    def resolve(self, visual_label, class_id=None, *, allow_fallback=False):
        """Resolve one visual label while keeping unsupported inputs unknown.

        Fallback entries are present to satisfy the exhaustive review request but
        are withheld by default because the five audio breeds are not a taxonomy.
        """
        key = _label_key(visual_label)
        if key in UNKNOWN_LABELS:
            return self._result("unmapped", None, None)
        matches = {_label_key(entry.visual_label): entry for entry in self.entries}
        entry = matches.get(key)
        if entry is None:
            return self._result("unmapped", None, None)
        if class_id is not None and (type(class_id) is not int or class_id != entry.class_id):
            return self._result("class_id_label_mismatch", None, None)
        if entry.mapping_strength == "fallback_heuristic" and not allow_fallback:
            return self._result("fallback_withheld", None, entry)
        return self._result("available_prior", entry.audio_family, entry)

    def checkpoint_matches(self, path):
        """Hash a bounded local checkpoint without deserializing or loading it."""
        path = Path(path)
        if path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= 256 * 1024 * 1024:
            raise ValueError("Expected a bounded regular visual checkpoint")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == self.visual_checkpoint_sha256

    def _result(self, status, family, entry):
        return {
            "status": status,
            "audio_family": family,
            "suggested_audio_family": entry.audio_family if entry is not None else None,
            "visual_class_id": entry.class_id if entry is not None else None,
            "visual_label": entry.visual_label if entry is not None else None,
            "mapping_strength": entry.mapping_strength if entry is not None else None,
            "rationale": entry.rationale if entry is not None else None,
            "mapping_version": self.version,
            "score_kind": "coarse_compatibility_family_not_breed_or_identity",
            "calibration_status": "unvalidated_curated_heuristic",
            "source_confirmation_allowed": False,
            "assigned_dog_id": None,
        }
