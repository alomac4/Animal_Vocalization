"""Conservative within-recording visual association over supplied features.

This module is disconnected from serving. It loads no encoder and establishes no
learned animal ReID accuracy or trusted profile enrollment. Similarities are
cosines, not identity probabilities; thresholds require held-out evaluation.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import math
import json

from .contracts import integer, seconds


def _name(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError(f'Expected a nonempty {field}')


def _finite(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'Expected finite {field}')


@dataclass(frozen=True)
class Scope:
    recording_id: str
    run_id: str

    def __post_init__(self):
        _name(self.recording_id, 'recording ID')
        _name(self.run_id, 'run ID')


@dataclass(frozen=True)
class EmbeddingSpec:
    encoder_version: str
    preprocessing_version: str
    dimension: int

    def __post_init__(self):
        _name(self.encoder_version, 'encoder version/hash')
        _name(self.preprocessing_version, 'preprocessing version/hash')
        integer(self.dimension, 'embedding dimension', 1)


@dataclass(frozen=True)
class Feature:
    values: tuple
    spec: EmbeddingSpec

    def __post_init__(self):
        if not isinstance(self.spec, EmbeddingSpec):
            raise ValueError('Expected embedding provenance')
        values = tuple(self.values)
        if len(values) != self.spec.dimension:
            raise ValueError('Embedding dimension differs from its declared version')
        for value in values:
            _finite(value, 'embedding value')
        object.__setattr__(self, 'values', values)


@dataclass(frozen=True)
class Observation:
    """One real detector observation in original frame/presentation coordinates.

    Sharpness is a caller-supplied measurement, not a calibrated quality score.
    Missing quality flags cannot qualify a crop for a gallery. Detection IDs are
    unique within each decoded frame and must preserve original ownership.
    """
    frame_index: int
    presentation_seconds: Fraction
    detection_id: str
    box: tuple
    feature: Feature | None = None
    sharpness: float | None = None
    occluded: bool | None = None
    overlapping: bool | None = None
    animal_detected: bool | None = None
    original_crop: bool = True
    duplicate_detection: bool = False

    def __post_init__(self):
        integer(self.frame_index, 'original video frame index')
        object.__setattr__(self, 'presentation_seconds', seconds(self.presentation_seconds))
        _name(self.detection_id, 'detection ID')
        box = tuple(self.box)
        if len(box) != 4:
            raise ValueError('Expected original half-open crop coordinates')
        for value in box:
            _finite(value, 'crop coordinate')
        if box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Invalid original crop bounds')
        object.__setattr__(self, 'box', box)
        if self.feature is not None and not isinstance(self.feature, Feature):
            raise ValueError('Expected versioned features')
        if self.sharpness is not None:
            _finite(self.sharpness, 'sharpness')
            if self.sharpness < 0:
                raise ValueError('Sharpness must be nonnegative')
        for name in ('occluded', 'overlapping', 'animal_detected'):
            if getattr(self, name) is not None and type(getattr(self, name)) is not bool:
                raise ValueError('Quality flags must be bool or missing')
        for name in ('original_crop', 'duplicate_detection'):
            if type(getattr(self, name)) is not bool:
                raise ValueError('Provenance flags must be boolean')


@dataclass(frozen=True)
class Tracklet:
    scope: Scope
    tracklet_id: str
    observations: tuple
    category: str | None = None
    breed_hint: str | None = None  # Display metadata only; deliberately unused.

    def __post_init__(self):
        if not isinstance(self.scope, Scope):
            raise ValueError('Expected recording/run scope')
        _name(self.tracklet_id, 'tracklet ID')
        observations = tuple(self.observations)
        if not observations or any(not isinstance(o, Observation) for o in observations):
            raise ValueError('Tracklets need real observations')
        for before, after in zip(observations, observations[1:]):
            if (after.frame_index <= before.frame_index or
                    after.presentation_seconds <= before.presentation_seconds):
                raise ValueError('Tracklet observations must be unique and ordered')
        if self.category is not None:
            _name(self.category, 'coarse category')
        object.__setattr__(self, 'observations', observations)


@dataclass(frozen=True)
class AssociationPolicy:
    min_crop_width: int
    min_crop_height: int
    min_sharpness: float
    min_gallery_views: int
    max_gallery_overlap_iou: float
    min_cosine_similarity: float
    runner_up_margin: float
    max_gap_seconds: float
    short_gap_seconds: float
    max_short_gap_displacement: float
    max_tracklets: int = 256
    max_observations_per_tracklet: int = 10000

    def __post_init__(self):
        for name in ('min_crop_width', 'min_crop_height', 'min_gallery_views',
                     'max_tracklets', 'max_observations_per_tracklet'):
            integer(getattr(self, name), name, 1)
        for name in ('min_sharpness', 'max_gallery_overlap_iou', 'min_cosine_similarity',
                     'runner_up_margin', 'max_gap_seconds', 'short_gap_seconds',
                     'max_short_gap_displacement'):
            _finite(getattr(self, name), name)
        if (self.min_sharpness < 0 or not 0 <= self.max_gallery_overlap_iou <= 1
                or not -1 <= self.min_cosine_similarity <= 1
                or not 0 < self.runner_up_margin <= 2
                or not 0 <= self.short_gap_seconds <= self.max_gap_seconds
                or self.max_gap_seconds <= 0 or self.max_short_gap_displacement < 0):
            raise ValueError('Invalid explicit association policy')


def _iou(first, second):
    area = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]))
    a = (first[2] - first[0]) * (first[3] - first[1])
    b = (second[2] - second[0]) * (second[3] - second[1])
    return area / (a + b - area)


def _unit(values):
    norm = math.hypot(*values)
    return tuple(value / norm for value in values) if norm and math.isfinite(norm) else None


def _inputs(tracklets, policy):
    tracklets = tuple(tracklets)
    if not isinstance(policy, AssociationPolicy) or len(tracklets) > policy.max_tracklets:
        raise ValueError('Association input exceeds policy budget')
    if any(not isinstance(t, Tracklet) for t in tracklets):
        raise ValueError('Expected tracklets')
    if len({t.tracklet_id for t in tracklets}) != len(tracklets):
        raise ValueError('Duplicate tracklet ID')
    if len({t.scope for t in tracklets}) > 1:
        raise ValueError('Cross-recording/run visual association is forbidden')
    frame_rows, ownership, frame_times = {}, set(), {}
    for tracklet in tracklets:
        if len(tracklet.observations) > policy.max_observations_per_tracklet:
            raise ValueError('Tracklet observation budget exceeded')
        for observation in tracklet.observations:
            key = observation.frame_index, observation.detection_id
            if key in ownership:
                raise ValueError('Duplicate detection ownership within an original frame')
            ownership.add(key)
            if (observation.frame_index in frame_times and
                    frame_times[observation.frame_index] != observation.presentation_seconds):
                raise ValueError('Original frame indices use inconsistent presentation clocks')
            frame_times[observation.frame_index] = observation.presentation_seconds
            frame_rows.setdefault(observation.frame_index, []).append((tracklet.tracklet_id, observation))
    times = [time for _, time in sorted(frame_times.items())]
    if any(after <= before for before, after in zip(times, times[1:])):
        raise ValueError('Original frame and presentation time orders disagree')
    return tuple(sorted(tracklets, key=lambda t: t.tracklet_id)), frame_rows


def _galleries(tracklets, frame_rows, policy):
    galleries, diagnostics = {}, {}
    for tracklet in tracklets:
        accepted, rejected = [], []
        for observation in tracklet.observations:
            reasons = []
            box = observation.box
            if box[2] - box[0] < policy.min_crop_width or box[3] - box[1] < policy.min_crop_height:
                reasons.append('tiny_crop')
            if observation.sharpness is None or observation.sharpness < policy.min_sharpness:
                reasons.append('missing_or_blurred_crop')
            if observation.occluded is not False:
                reasons.append('occluded_or_unknown')
            if observation.overlapping is not False or any(
                    other != tracklet.tracklet_id and _iou(box, row.box) > policy.max_gallery_overlap_iou
                    for other, row in frame_rows[observation.frame_index]):
                reasons.append('overlap_or_unknown')
            if observation.animal_detected is not True:
                reasons.append('animal_unconfirmed')
            if not observation.original_crop:
                reasons.append('enhanced_crop')
            if observation.duplicate_detection:
                reasons.append('duplicate_detection')
            if observation.feature is None or _unit(observation.feature.values) is None:
                reasons.append('missing_or_zero_embedding')
            if reasons:
                rejected.append({'frame_index': observation.frame_index, 'reasons': reasons})
            else:
                accepted.append(observation.feature)
        specs = {feature.spec for feature in accepted}
        status = 'usable'
        if len(specs) > 1:
            status = 'incompatible_embedding_specs'
        elif len(accepted) < policy.min_gallery_views:
            status = 'insufficient_gallery_views'
        else:
            units = [_unit(feature.values) for feature in accepted]
            mean = _unit(tuple(sum(values) for values in zip(*units)))
            if mean is None:
                status = 'cancelled_gallery_vector'
            else:
                galleries[tracklet.tracklet_id] = (accepted[0].spec, mean)
        diagnostics[tracklet.tracklet_id] = {'status': status, 'accepted_view_count': len(accepted),
                                           'embedding_spec': asdict(accepted[0].spec) if len(specs) == 1 else None,
                                           'rejected_views': rejected}
    return galleries, diagnostics


class CannotLinkGroups:
    """Small deterministic graph guard; validates transitive merges independently.

    Lifetime envelopes deliberately err toward cannot-link: interleaved sparse
    tracklets may stay unresolved even without an exact shared observed frame.
    This graph accepts hypotheses, not verified individual identities.
    """
    def __init__(self, tracklets, explicit_cannot_links=()):
        tracklets = tuple(tracklets)
        if (any(not isinstance(t, Tracklet) for t in tracklets)
                or len({t.scope for t in tracklets}) > 1
                or len({t.tracklet_id for t in tracklets}) != len(tracklets)):
            raise ValueError('Cannot-link graph requires unique tracklets from one recording/run')
        self.members = {t.tracklet_id: {t.tracklet_id} for t in tracklets}
        self.parents = {key: key for key in self.members}
        self.cannot = set()
        for i, left in enumerate(tracklets):
            for right in tracklets[i + 1:]:
                if max(left.observations[0].frame_index, right.observations[0].frame_index) <= min(
                        left.observations[-1].frame_index, right.observations[-1].frame_index):
                    self.cannot.add(frozenset((left.tracklet_id, right.tracklet_id)))
        for pair in explicit_cannot_links:
            if isinstance(pair, str):
                raise ValueError('Cannot-link references must be pairs of tracklet IDs')
            pair = frozenset(pair)
            if len(pair) != 2 or not pair <= self.parents.keys():
                raise ValueError('Invalid explicit cannot-link reference')
            self.cannot.add(pair)

    def root(self, key):
        while self.parents[key] != key:
            key = self.parents[key]
        return key

    def merge(self, first, second):
        if first not in self.parents or second not in self.parents:
            raise ValueError('Unknown tracklet in merge hypothesis')
        left, right = self.root(first), self.root(second)
        if left == right:
            return True
        if any(frozenset((a, b)) in self.cannot for a in self.members[left] for b in self.members[right]):
            return False
        root, other = sorted((left, right))
        self.parents[other] = root
        self.members[root].update(self.members.pop(other))
        return True


def associate_tracklets(tracklets, policy, *, explicit_cannot_links=()):
    tracklets, frame_rows = _inputs(tracklets, policy)
    galleries, quality = _galleries(tracklets, frame_rows, policy)
    graph = CannotLinkGroups(tracklets, explicit_cannot_links)
    rows, columns, rejected = {}, {}, []
    for before in tracklets:
        for after in tracklets:
            a, b = before.observations[-1], after.observations[0]
            gap = b.presentation_seconds - a.presentation_seconds
            if gap <= 0 or gap > seconds(policy.max_gap_seconds):
                continue
            pair = before.tracklet_id, after.tracklet_id
            if frozenset(pair) in graph.cannot:
                continue
            if before.category is not None and after.category is not None and before.category != after.category:
                rejected.append({'tracklet_ids': list(pair), 'reason': 'category_incompatible'})
                continue
            if any(key not in galleries for key in pair):
                continue
            first, second = (galleries[key] for key in pair)
            if first[0] != second[0]:
                rejected.append({'tracklet_ids': list(pair), 'reason': 'incompatible_embedding_specs'})
                continue
            if gap <= seconds(policy.short_gap_seconds):
                diagonal = max(math.hypot(a.box[2] - a.box[0], a.box[3] - a.box[1]),
                               math.hypot(b.box[2] - b.box[0], b.box[3] - b.box[1]))
                displacement = math.hypot((a.box[0] + a.box[2] - b.box[0] - b.box[2]) / 2,
                                          (a.box[1] + a.box[3] - b.box[1] - b.box[3]) / 2) / diagonal
                if displacement > policy.max_short_gap_displacement:
                    rejected.append({'tracklet_ids': list(pair), 'reason': 'short_gap_position_incompatible'})
                    continue
            similarity = max(-1.0, min(1.0, sum(a * b for a, b in zip(first[1], second[1]))))
            rows.setdefault(pair[0], []).append((similarity, pair[1]))
            columns.setdefault(pair[1], []).append((similarity, pair[0]))
    hypotheses = []
    for first, choices in rows.items():
        choices.sort(key=lambda item: (-item[0], item[1]))
        score, second = choices[0]
        reverse = sorted(columns[second], key=lambda item: (-item[0], item[1]))
        if score < policy.min_cosine_similarity:
            rejected.append({'tracklet_ids': [first, second], 'reason': 'low_similarity'})
        elif reverse[0][1] != first:
            rejected.append({'tracklet_ids': [first, second], 'reason': 'not_mutual_best'})
        elif ((len(choices) > 1 and score - choices[1][0] < policy.runner_up_margin) or
              (len(reverse) > 1 and score - reverse[1][0] < policy.runner_up_margin)):
            rejected.append({'tracklet_ids': [first, second], 'reason': 'ambiguous_runner_up'})
        else:
            hypotheses.append((score, first, second))
    links = []
    for score, first, second in sorted(hypotheses, key=lambda edge: (-edge[0], edge[1], edge[2])):
        accepted = graph.merge(first, second)
        links.append({'tracklet_ids': [first, second], 'cosine_similarity': score,
                      'status': 'linked_hypothesis' if accepted else 'rejected_transitive_cannot_link'})
    groups = {}
    scope = tracklets[0].scope if tracklets else None
    for tracklet in tracklets:
        groups.setdefault(graph.root(tracklet.tracklet_id), []).append(tracklet.tracklet_id)
    mapping, identities = {}, []
    for members in sorted(groups.values()):
        key = json.dumps([scope.recording_id, scope.run_id, members], separators=(',', ':'))
        identity = 'visual_' + hashlib.sha256(key.encode()).hexdigest()[:24]
        mapping.update((member, identity) for member in members)
        identities.append({'visual_identity_id': identity, 'tracklet_ids': members,
                           'status': 'linked_hypothesis' if len(members) > 1 else 'unresolved_tracklet'})
    return {'schema_version': '1.0', 'scope': asdict(scope) if scope else None,
            'policy': asdict(policy),
            'feature_role': 'supplied_features_not_validated_animal_reid',
            'score_semantics': 'cosine_similarity_not_identity_probability',
            'tracklet_to_visual_identity': mapping, 'visual_identities': identities,
            'cannot_links': sorted(sorted(pair) for pair in graph.cannot),
            'gallery_quality': quality, 'links': links, 'rejected_links': rejected}


def display_id_mapping(association, *, identity_order=None):
    """Return presentation numbers separately; never rewrite source mappings."""
    identities = sorted({row['visual_identity_id'] for row in association['visual_identities']})
    order = identities if identity_order is None else list(identity_order)
    if len(order) != len(identities) or set(order) != set(identities):
        raise ValueError('Display order must contain every visual identity exactly once')
    return {identity: index + 1 for index, identity in enumerate(order)}
