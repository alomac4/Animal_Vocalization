"""Job-ephemeral acoustic profile contracts and exploratory cosine hypotheses.

No files, databases, model downloads, household recordings, or automatic trusted
identity assignments are created. Human anchors are distinct from validated
profile banks; five anchors only permit validation, never automatic trust.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import threading
from types import MappingProxyType

from .contracts import integer


class ProfileError(ValueError):
    pass


class VersionConflict(ProfileError):
    pass


class ProfileNotFound(KeyError):
    pass


def _id(value, field):
    if not isinstance(value, str) or not value:
        raise ProfileError(f'Expected nonempty {field}')


def _sha(value, field):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ProfileError(f'Expected lowercase SHA-256 {field}')


def _unit(values):
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ProfileError('Nonfinite or corrupt embedding')
    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ProfileError('Zero or corrupt embedding norm')
    return tuple(value / norm for value in values)


@dataclass(frozen=True)
class EncoderSpec:
    encoder_sha256: str
    encoder_version: str
    preprocessing_version: str
    dimension: int

    def __post_init__(self):
        _sha(self.encoder_sha256, 'encoder hash')
        _id(self.encoder_version, 'encoder version')
        _id(self.preprocessing_version, 'preprocessing version')
        integer(self.dimension, 'embedding dimension', 1)
        if self.dimension > 4096:
            raise ProfileError('Embedding dimension exceeds ephemeral pilot budget')


@dataclass(frozen=True)
class RecordingScope:
    recording_id: str
    owner_id: str
    session_id: str
    source_sha256: str

    def __post_init__(self):
        for field in ('recording_id', 'owner_id', 'session_id'):
            _id(getattr(self, field), field)
        _sha(self.source_sha256, 'source hash')


@dataclass(frozen=True)
class AnchorQuality:
    single_source: bool | None = None
    clean_audio: bool | None = None
    clipped_audio: bool | None = None
    modality_conflict: bool | None = None
    separated_audio: bool = False

    def __post_init__(self):
        for field in ('single_source', 'clean_audio', 'clipped_audio', 'modality_conflict'):
            value = getattr(self, field)
            if value is not None and type(value) is not bool:
                raise ProfileError('Quality assessments must be boolean or missing')
        if type(self.separated_audio) is not bool:
            raise ProfileError('Separation provenance must be explicit')

    def rejection(self):
        if self.modality_conflict is True:
            return 'modality_conflict'
        if self.single_source is not True:
            return 'mixture_or_unknown_source_count'
        if self.separated_audio:
            return 'separation_not_independently_validated'
        if self.clean_audio is not True or self.clipped_audio is not False or self.modality_conflict is not False:
            return 'low_or_unassessed_quality'
        return None


@dataclass(frozen=True)
class AcousticObservation:
    owner_id: str
    recording_id: str
    session_id: str
    event_id: str
    source_sha256: str
    content_sha256: str
    start_sample: int
    end_sample: int
    sample_rate: int
    species: str
    call_type: str
    encoder: EncoderSpec
    embedding: tuple
    quality: AnchorQuality

    def __post_init__(self):
        for field in ('owner_id', 'recording_id', 'session_id', 'event_id', 'species', 'call_type'):
            _id(getattr(self, field), field)
        _sha(self.source_sha256, 'source hash')
        _sha(self.content_sha256, 'waveform content hash')
        integer(self.start_sample, 'start sample')
        integer(self.end_sample, 'end sample', 1)
        integer(self.sample_rate, 'sample rate', 1)
        if self.end_sample <= self.start_sample:
            raise ProfileError('Expected positive half-open source bounds')
        if not isinstance(self.encoder, EncoderSpec) or not isinstance(self.quality, AnchorQuality):
            raise ProfileError('Expected encoder and quality contracts')
        values = tuple(self.embedding)
        if len(values) != self.encoder.dimension:
            raise ProfileError('Embedding dimension mismatch')
        _unit(values)
        object.__setattr__(self, 'embedding', values)


@dataclass(frozen=True)
class Anchor:
    anchor_id: str
    observation: AcousticObservation
    label_source: str
    evidence_id: str
    reviewer_id: str | None = None
    dependency_evidence_ids: tuple = ()

    def __post_init__(self):
        _id(self.anchor_id, 'anchor ID')
        _id(self.evidence_id, 'evidence ID')
        if not isinstance(self.observation, AcousticObservation):
            raise ProfileError('Expected acoustic observation')
        if self.label_source not in ('human_verified', 'av_high_confidence', 'acoustic_match', 'backtracked_pseudo'):
            raise ProfileError('Unknown evidence role')
        if self.reviewer_id is not None:
            _id(self.reviewer_id, 'reviewer ID')
        dependencies = tuple(self.dependency_evidence_ids)
        if any(not isinstance(value, str) or not value for value in dependencies) or len(set(dependencies)) != len(dependencies):
            raise ProfileError('Invalid evidence dependencies')
        object.__setattr__(self, 'dependency_evidence_ids', dependencies)

    @property
    def trusted_anchor(self):
        return (self.label_source == 'human_verified' and self.reviewer_id is not None
                and not self.dependency_evidence_ids and self.observation.quality.rejection() is None)


@dataclass(frozen=True)
class EnrollmentPolicy:
    min_validation_anchors: int = 5
    min_diverse_sessions: int = 2
    min_diverse_recordings: int = 2

    def __post_init__(self):
        integer(self.min_validation_anchors, 'validation anchor minimum', 5)
        integer(self.min_diverse_sessions, 'session diversity minimum', 1)
        integer(self.min_diverse_recordings, 'recording diversity minimum', 1)


@dataclass(frozen=True)
class CallTypeBank:
    call_type: str
    anchor_ids: tuple
    human_verified_anchor_ids: tuple
    provisional_av_anchor_ids: tuple
    independent_human_observations: int
    distinct_sessions: int
    distinct_recordings: int
    enrollment_status: str
    prototype: tuple | None
    prototype_role: str = 'human_verified_only_exploratory'
    trusted_for_identity: bool = False


@dataclass(frozen=True)
class ProfileRevision:
    job_id: str
    owner_id: str
    profile_id: str
    recording_id: str
    species: str
    encoder: EncoderSpec
    version: int
    revision_id: str
    anchors: tuple
    banks: tuple
    added_anchor_ids: tuple
    removed_anchor_ids: tuple
    revoked_evidence_ids: tuple
    revoked_revision_ids: tuple
    previous_revision_id: str | None
    reason: str
    timestamp: str
    storage_scope: str = 'job_ephemeral_memory_only'


@dataclass(frozen=True)
class ProfileRevocation:
    job_id: str
    owner_id: str
    profile_id: str
    version: int
    revoked_anchor_ids: tuple
    revoked_evidence_ids: tuple
    revoked_revision_ids: tuple
    reason: str
    timestamp: str


@dataclass(frozen=True)
class MatchingPolicy:
    min_cosine_similarity: float
    runner_up_margin: float
    min_independent_events: int = 2
    validation_reference: str | None = None

    def __post_init__(self):
        for value in (self.min_cosine_similarity, self.runner_up_margin):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ProfileError('Matching cutoffs must be finite')
        if not -1 <= self.min_cosine_similarity <= 1 or not 0 < self.runner_up_margin <= 2:
            raise ProfileError('Invalid cosine threshold/margin')
        integer(self.min_independent_events, 'independent query minimum', 1)
        if self.validation_reference is not None:
            _id(self.validation_reference, 'independent validation reference')


def _same_event(left, right):
    if (left.recording_id, left.event_id) == (right.recording_id, right.event_id):
        return True
    if left.content_sha256 == right.content_sha256:
        return True
    if left.source_sha256 == right.source_sha256:
        if left.sample_rate != right.sample_rate:
            raise ProfileError('Same source hash uses incompatible original sample clocks')
        return max(left.start_sample, right.start_sample) < min(left.end_sample, right.end_sample)
    return False


class EphemeralProfileStore:
    """Locked, versioned job memory. Caller owns recording/consent provenance.

    Same-owner cross-recording operations require an explicit consent reference.
    Nothing is persisted and no method automatically promotes a bank to trusted.
    Immutable revisions plus revocation IDs allow a separate ledger to invalidate
    suggestions. Deletion removes all retained vectors/history for that profile.
    """
    def __init__(self, job_id, recordings, *, enrollment_policy=EnrollmentPolicy(),
                 cross_recording_consent_id=None, max_profiles=128, max_anchors=128, max_revisions=512):
        _id(job_id, 'job ID')
        recordings = tuple(recordings)
        if not recordings or any(not isinstance(row, RecordingScope) for row in recordings):
            raise ProfileError('Expected recording ownership bindings')
        if len({row.recording_id for row in recordings}) != len(recordings):
            raise ProfileError('Duplicate recording scope')
        if not isinstance(enrollment_policy, EnrollmentPolicy):
            raise ProfileError('Expected enrollment policy')
        if cross_recording_consent_id is not None:
            _id(cross_recording_consent_id, 'explicit cross-recording consent reference')
        for name, value in (('profile limit', max_profiles), ('anchor limit', max_anchors), ('revision limit', max_revisions)):
            integer(value, name, 1)
        self.job_id, self.recordings, self.policy = job_id, MappingProxyType({row.recording_id: row for row in recordings}), enrollment_policy
        self.cross_recording_consent_id = cross_recording_consent_id
        self.max_profiles, self.max_anchors, self.max_revisions = max_profiles, max_anchors, max_revisions
        self._history, self._seen_anchors, self._seen_evidence = {}, {}, {}
        self._revoked_revisions, self._retired = set(), set()
        self._lock = threading.RLock()

    def _recording(self, owner_id, recording_id):
        row = self.recordings.get(recording_id)
        if row is None or row.owner_id != owner_id:
            raise ProfileNotFound('Recording/profile not found in owner scope')
        return row

    def _current(self, owner_id, profile_id):
        try:
            return self._history[(owner_id, profile_id)][-1]
        except KeyError:
            raise ProfileNotFound('Recording/profile not found in owner scope') from None

    def _cas(self, owner_id, profile_id, expected_version):
        integer(expected_version, 'expected profile version')
        revision = self._current(owner_id, profile_id)
        if revision.version != expected_version:
            raise VersionConflict('Profile changed; reload the expected version')
        return revision

    def _banks(self, anchors):
        banks = []
        for call_type in sorted({a.observation.call_type for a in anchors}):
            members = tuple(a for a in anchors if a.observation.call_type == call_type)
            humans = tuple(a for a in members if a.trusted_anchor)
            sessions = len({a.observation.session_id for a in humans})
            recordings = len({a.observation.source_sha256 for a in humans})
            count, prototype = len(humans), None
            if humans:
                units = [_unit(a.observation.embedding) for a in humans]
                total = tuple(sum(values) for values in zip(*units))
                if math.hypot(*total):
                    prototype = _unit(total)
            status = 'candidate' if count >= 3 else 'provisional'
            if (count >= self.policy.min_validation_anchors and sessions >= self.policy.min_diverse_sessions
                    and recordings >= self.policy.min_diverse_recordings):
                status = 'eligible_for_validation'
            if humans and prototype is None:
                status = 'conflicting_prototype'
            banks.append(CallTypeBank(call_type, tuple(a.anchor_id for a in members),
                tuple(a.anchor_id for a in humans), tuple(a.anchor_id for a in members if not a.trusted_anchor),
                count, sessions, recordings, status, prototype))
        return tuple(banks)

    def _revision(self, owner_id, profile_id, recording_id, species, encoder, anchors, reason, previous=None):
        _id(reason, 'revision reason')
        version = previous.version + 1 if previous else 0
        if version >= self.max_revisions:
            raise ProfileError('Ephemeral revision budget exceeded')
        old = {a.anchor_id: a for a in previous.anchors} if previous else {}
        new = {a.anchor_id: a for a in anchors}
        removed, added = tuple(sorted(old.keys() - new.keys())), tuple(sorted(new.keys() - old.keys()))
        evidence = tuple(sorted(old[key].evidence_id for key in removed))
        history = self._history.get((owner_id, profile_id), ())
        revoked = tuple(row.revision_id for row in history if any(a.anchor_id in removed for a in row.anchors))
        rid = 'profile_revision_' + hashlib.sha256(json.dumps([self.job_id, owner_id, profile_id, version]).encode()).hexdigest()[:24]
        return ProfileRevision(self.job_id, owner_id, profile_id, recording_id, species, encoder,
            version, rid, tuple(sorted(anchors, key=lambda a: a.anchor_id)), self._banks(anchors),
            added, removed, evidence, revoked, previous.revision_id if previous else None,
            reason, datetime.now(timezone.utc).isoformat())

    def create_profile(self, owner_id, profile_id, species, recording_id, encoder_spec, *, reason):
        with self._lock:
            for field, value in (('owner ID', owner_id), ('profile ID', profile_id), ('species', species)):
                _id(value, field)
            self._recording(owner_id, recording_id)
            if not isinstance(encoder_spec, EncoderSpec):
                raise ProfileError('Expected pinned encoder spec')
            key = owner_id, profile_id
            if key in self._history or key in self._retired:
                raise ProfileError('Profile ID already exists or was retired in this job')
            if len(self._history) >= self.max_profiles:
                raise ProfileError('Ephemeral profile budget exceeded')
            revision = self._revision(owner_id, profile_id, recording_id, species, encoder_spec, (), reason)
            self._history[key] = [revision]
            return revision

    def snapshot(self, owner_id, profile_id, version=None):
        with self._lock:
            current = self._current(owner_id, profile_id)
            if version is None:
                return current
            integer(version, 'profile version')
            try:
                return self._history[(owner_id, profile_id)][version]
            except IndexError:
                raise ProfileNotFound('Profile version not found') from None

    def list_profiles(self, owner_id):
        with self._lock:
            return tuple(self._history[key][-1] for key in sorted(self._history) if key[0] == owner_id)

    def _validate_observation(self, owner_id, observation, recording_id=None):
        if not isinstance(observation, AcousticObservation) or observation.owner_id != owner_id:
            raise ProfileError('Observation does not belong to requested owner')
        recording = self._recording(owner_id, observation.recording_id)
        if observation.session_id != recording.session_id or observation.source_sha256 != recording.source_sha256:
            raise ProfileError('Observation conflicts with source/session provenance')
        if recording_id is not None and observation.recording_id != recording_id and self.cross_recording_consent_id is None:
            raise ProfileError('Cross-recording identity requires explicit consent')

    def _publish(self, previous, anchors, reason):
        revision = self._revision(previous.owner_id, previous.profile_id, previous.recording_id,
                                  previous.species, previous.encoder, anchors, reason, previous)
        self._history[(previous.owner_id, previous.profile_id)].append(revision)
        self._revoked_revisions.update((previous.owner_id, rid) for rid in revision.revoked_revision_ids)
        return revision

    def enroll(self, owner_id, profile_id, anchor, *, expected_version, reason):
        with self._lock:
            current = self._cas(owner_id, profile_id, expected_version)
            if not isinstance(anchor, Anchor):
                raise ProfileError('Expected anchor contract')
            if anchor.label_source in ('acoustic_match', 'backtracked_pseudo') or anchor.dependency_evidence_ids:
                raise ProfileError('Dependent/acoustic/pseudo evidence cannot enroll')
            if anchor.label_source == 'human_verified' and anchor.reviewer_id is None:
                raise ProfileError('Human verification requires a named reviewer')
            observation = anchor.observation
            self._validate_observation(owner_id, observation, current.recording_id)
            if observation.encoder != current.encoder or observation.species != current.species:
                raise ProfileError('Anchor encoder/species incompatible with profile')
            rejected = observation.quality.rejection()
            if rejected:
                raise ProfileError(rejected)
            if len(current.anchors) >= self.max_anchors:
                raise ProfileError('Ephemeral anchor budget exceeded')
            if (owner_id, anchor.anchor_id) in self._seen_anchors or (owner_id, anchor.evidence_id) in self._seen_evidence:
                raise ProfileError('Anchor/evidence IDs cannot be reused')
            for profile in self.list_profiles(owner_id):
                for existing in profile.anchors:
                    if _same_event(observation, existing.observation):
                        raise ProfileError('Duplicate waveform/source event cannot inflate independence')
            revision = self._publish(current, (*current.anchors, anchor), reason)
            self._seen_anchors[(owner_id, anchor.anchor_id)] = profile_id
            self._seen_evidence[(owner_id, anchor.evidence_id)] = profile_id
            return revision

    def remove_anchor(self, owner_id, profile_id, anchor_id, *, expected_version, reason):
        with self._lock:
            current = self._cas(owner_id, profile_id, expected_version)
            if anchor_id not in {a.anchor_id for a in current.anchors}:
                raise ProfileNotFound('Anchor not found')
            return self._publish(current, tuple(a for a in current.anchors if a.anchor_id != anchor_id), reason)

    def rollback(self, owner_id, profile_id, target_version, *, expected_version, reason):
        with self._lock:
            current = self._cas(owner_id, profile_id, expected_version)
            target = self.snapshot(owner_id, profile_id, target_version)
            if (owner_id, target.revision_id) in self._revoked_revisions:
                raise ProfileError('Cannot restore a revoked anchor revision')
            # An anchor revoked in any later revision must not be resurrected.
            removed_ids = {anchor for row in self._history[(owner_id, profile_id)] for anchor in row.removed_anchor_ids}
            if any(a.anchor_id in removed_ids for a in target.anchors):
                raise ProfileError('Cannot restore revoked anchors')
            return self._publish(current, target.anchors, reason)

    def is_revision_active(self, owner_id, profile_id, version):
        with self._lock:
            try:
                revision = self.snapshot(owner_id, profile_id, version)
            except ProfileNotFound:
                return False
            return (owner_id, revision.revision_id) not in self._revoked_revisions

    def delete_profile(self, owner_id, profile_id, *, expected_version, reason):
        with self._lock:
            current = self._cas(owner_id, profile_id, expected_version)
            _id(reason, 'deletion reason')
            history = self._history.pop((owner_id, profile_id))
            self._retired.add((owner_id, profile_id))
            # Keep opaque ID tombstones, but no vectors/history, so deleted
            # dependency IDs cannot silently acquire another meaning in this job.
            revision_ids = tuple(row.revision_id for row in history)
            self._revoked_revisions.update((owner_id, rid) for rid in revision_ids)
            return ProfileRevocation(self.job_id, owner_id, profile_id, current.version + 1,
                tuple(sorted({a.anchor_id for row in history for a in row.anchors})),
                tuple(sorted({a.evidence_id for row in history for a in row.anchors})),
                revision_ids, reason, datetime.now(timezone.utc).isoformat())

    def match(self, owner_id, observations, policy, *, frozen_versions=None, visual_profile_id=None):
        """Return reversible acoustic hypotheses; never assign or enroll identity."""
        with self._lock:
            if not isinstance(policy, MatchingPolicy):
                raise ProfileError('Expected explicit matching policy')
            observations = tuple(observations)
            if not observations or len(observations) > self.max_anchors:
                raise ProfileError('Expected bounded independent query observations')
            for observation in observations:
                self._validate_observation(owner_id, observation)
            first = observations[0]
            if any((row.encoder, row.call_type, row.species) != (first.encoder, first.call_type, first.species)
                   for row in observations):
                raise ProfileError('Query encoder/call-type/species banks cannot be mixed')
            result = {'status': 'unknown', 'reason': None, 'assigned_profile_id': None,
                      'suggested_profile_id': None, 'ranked_profiles': [], 'evidence_ids': [],
                      'label_source': 'acoustic_match', 'eligible_for_enrollment': False,
                      'trusted_identity': False, 'requires_review': True,
                      'threshold_config': asdict(policy),
                      'score_semantics': 'cosine_similarity_not_identity_probability',
                      'validation_status': 'validation_reference_supplied' if policy.validation_reference else 'unvalidated_exploratory',
                      'validation_reference': policy.validation_reference,
                      'independent_query_events': len(observations)}
            if any(row.quality.rejection() == 'modality_conflict' for row in observations):
                return {**result, 'status': 'modality_conflict', 'reason': 'query_modalities_disagree'}
            if any(row.quality.rejection() for row in observations):
                return {**result, 'reason': 'query_quality_rejected'}
            if frozen_versions is not None and not isinstance(frozen_versions, dict):
                raise ProfileError('Frozen versions must map profile IDs to immutable versions')
            candidates = (self.list_profiles(owner_id) if frozen_versions is None else
                          tuple(self.snapshot(owner_id, pid, version) for pid, version in sorted(frozen_versions.items())))
            for profile in candidates:
                if not self.is_revision_active(owner_id, profile.profile_id, profile.version):
                    raise ProfileError('Frozen profile version was revoked')
            for i, observation in enumerate(observations):
                if any(_same_event(observation, anchor.observation)
                       for profile in candidates for anchor in profile.anchors):
                    return {**result, 'reason': 'query_is_enrollment_evidence'}
                if any(_same_event(observation, other) for other in observations[i + 1:]):
                    raise ProfileError('Repeated queries do not provide independent evidence')
            if len(observations) < policy.min_independent_events:
                return {**result, 'reason': 'insufficient_independent_query_events'}
            if self.cross_recording_consent_id is None and len({row.recording_id for row in observations}) > 1:
                raise ProfileError('Cross-recording matching requires explicit consent')
            if visual_profile_id is not None:
                self._current(owner_id, visual_profile_id)
            incompatible = False
            for profile in candidates:
                if not self.is_revision_active(owner_id, profile.profile_id, profile.version):
                    raise ProfileError('Frozen profile version was revoked')
                if profile.species != first.species:
                    continue
                if any(row.recording_id != profile.recording_id for row in observations) and self.cross_recording_consent_id is None:
                    continue
                if profile.encoder != first.encoder:
                    incompatible = True
                    continue
                bank = next((bank for bank in profile.banks if bank.call_type == first.call_type), None)
                if bank is None or bank.prototype is None:
                    continue
                if any(_same_event(query, anchor.observation) for query in observations for anchor in profile.anchors):
                    continue  # Never report a bank scoring its own enrollment waveform.
                scores = [max(-1., min(1., sum(a * b for a, b in zip(_unit(row.embedding), bank.prototype))))
                          for row in observations]
                result['ranked_profiles'].append({'profile_id': profile.profile_id, 'profile_version': profile.version,
                    'revision_id': profile.revision_id, 'cosine_similarity': min(scores),
                    'query_cosine_similarities': scores, 'enrollment_status': bank.enrollment_status,
                    'trusted_for_identity': False,
                    'anchor_ids': list(bank.human_verified_anchor_ids),
                    'evidence_ids': [a.evidence_id for a in profile.anchors if a.anchor_id in bank.human_verified_anchor_ids]})
            result['ranked_profiles'].sort(key=lambda row: (-row['cosine_similarity'], row['profile_id']))
            ranked = result['ranked_profiles']
            if not ranked:
                return {**result, 'reason': 'incompatible_encoder' if incompatible else 'no_eligible_independent_bank'}
            best = ranked[0]
            if best['cosine_similarity'] < policy.min_cosine_similarity:
                return {**result, 'reason': 'below_unknown_rejection_threshold'}
            if len(ranked) > 1 and best['cosine_similarity'] - ranked[1]['cosine_similarity'] < policy.runner_up_margin:
                return {**result, 'status': 'ambiguous', 'reason': 'runner_up_margin'}
            if visual_profile_id is not None and best['profile_id'] != visual_profile_id:
                return {**result, 'status': 'modality_conflict', 'reason': 'acoustic_visual_profile_disagreement'}
            return {**result, 'status': 'experimental_hypothesis', 'suggested_profile_id': best['profile_id'],
                    'evidence_ids': best['evidence_ids']}
