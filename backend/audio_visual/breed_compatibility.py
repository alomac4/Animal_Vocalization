"""Optional semantic breed evidence, never vocalizer identity or confirmation.

The caller supplies a versioned matrix with explicit provenance. No genetic/group relationship
is silently treated as a measured acoustic similarity. This module loads no model. The opt-in experimental bark matcher uses its
output only as supporting evidence, never trusted enrollment or source assignment.
"""
from dataclasses import dataclass
import math
import re

UNKNOWN_LABELS = frozenset(('unknown', 'unknown_breed', 'breed_unknown', 'mixed', 'mixed_breed', 'crossbreed', 'mutt'))

def label_key(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        raise ValueError('Expected a bounded breed label')
    key = re.sub(r'[^a-z0-9]+', '_', value.casefold()).strip('_')
    if not key or not key[0].isalpha():
        raise ValueError('Expected a breed name, not a model class index')
    return key


def _weight(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Expected finite evidence weight in[0,1]')
    return float(value)


@dataclass(frozen=True)
class BreedSemanticTable:
    version: str
    provenance: str
    evidence_kind: str
    labels: tuple
    aliases: tuple
    similarities: tuple

    @classmethod
    def from_dict(cls, data):
        if (not isinstance(data, dict) or not isinstance(data.get('version'), str)
                or not 1 <= len(data['version']) <= 128
                or not isinstance(data.get('provenance'), str) or not 1 <= len(data['provenance']) <= 2048
                or data.get('evidence_kind') not in ('curated_prior', 'measured_audio_similarity', 'synthetic_fixture')):
            raise ValueError('A versioned table and explicit evidence provenance are required')
        raw = data.get('labels')
        if not isinstance(raw, list) or not 1 <= len(raw) <= 512:
            raise ValueError('Expected1..512 canonical labels')
        labels = tuple(label_key(v) for v in raw)
        if len(set(labels)) != len(labels) or any(v in UNKNOWN_LABELS for v in labels):
            raise ValueError('Unknown/mixed labels cannot become known pure-breed evidence')
        aliases = {v: v for v in labels}
        raw_aliases = data.get('aliases', {})
        if not isinstance(raw_aliases, dict) or len(raw_aliases) > 2048:
            raise ValueError('Too many aliases')
        for name, target in raw_aliases.items():
            name, target = label_key(name), label_key(target)
            if name in UNKNOWN_LABELS or target not in labels or (name in aliases and aliases[name] != target):
                raise ValueError('Ambiguous alias or unknown canonical target')
            aliases[name] = target
        raw_pairs = data.get('similarities', [])
        if not isinstance(raw_pairs, list) or len(raw_pairs) > 131328:
            raise ValueError('Semantic matrix exceeds bounded pair count')
        pairs = {}
        for pair in raw_pairs:
            if not isinstance(pair, dict) or not all(k in pair for k in ('left', 'right', 'similarity')):
                raise ValueError('Invalid semantic pair')
            left, right = label_key(pair['left']), label_key(pair['right'])
            if left not in labels or right not in labels:
                raise ValueError('Matrix pair refers to an unknown canonical label')
            value = _weight(pair['similarity'])
            key = tuple(sorted((left, right)))
            if key in pairs or (left == right and value != 1):
                raise ValueError('Duplicate pair or invalid diagonal')
            pairs[key] = value
        return cls(data['version'], data['provenance'], data['evidence_kind'], labels,
                   tuple(sorted(aliases.items())), tuple(sorted(pairs.items())))


def _evidence(weights, aliases):
    if not isinstance(weights, dict) or len(weights) > 512:
        raise ValueError('Expected a bounded breed evidence distribution')
    canonical = {}
    total = 0.0
    for name, value in weights.items():
        value = _weight(value)
        total += value
        key = aliases.get(label_key(name))
        if key is not None:
            canonical[key] = canonical.get(key, 0.0) + value
    if total > 1 + 1e-9:
        raise ValueError('Do not normalize arbitrary confidences or counts into probabilities')
    return canonical


def breed_compatibility(audio_weights, visual_weights, table):
    """Compute sum(a_i * S_ij * v_j), preserving missing/unsupported mass.

    Inputs are normalized evidence weights with any omitted mass unresolved.
    Raw detector confidences/vote counts are not assumed calibrated posteriors.
    Missing matrix cells mean unknown, not zero compatibility. Broad audio types
    must remain distinct canonical nodes unless their equivalence is established.
    """
    if not isinstance(table, BreedSemanticTable):
        raise ValueError('Expected a reviewed semantic table')
    aliases, pairs = dict(table.aliases), dict(table.similarities)
    audio, visual = _evidence(audio_weights, aliases), _evidence(visual_weights, aliases)
    coverage, weighted = 0.0, 0.0
    for left, a in audio.items():
        for right, v in visual.items():
            similarity = 1.0 if left == right else pairs.get(tuple(sorted((left, right))))
            if similarity is not None:
                mass = a * v
                coverage += mass
                weighted += mass * similarity
    return {'table_version': table.version, 'table_provenance': table.provenance,
            'evidence_kind': table.evidence_kind,
            'status': 'available_prior' if coverage > 0 else 'unavailable',
            'compatibility_given_supported_pairs': weighted / coverage if coverage > 0 else None,
            'supported_pair_mass': coverage, 'unresolved_pair_mass': max(0.0, 1-coverage),
            'weighted_compatibility_mass': weighted,
            'score_kind': 'semantic_compatibility_not_identity_probability',
            'calibration_status': 'uncalibrated', 'source_confirmation_allowed': False,
            'assigned_dog_id': None, 'trusted_enrollment_allowed': False}
