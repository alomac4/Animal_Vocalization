"""Ephemeral, reversible within-recording identity suggestions over frozen evidence.

No model is loaded and no recording/profile is persisted. Human anchors and
machine suggestions have distinct roles. Accepting a suggestion for display does
not turn it into trusted enrollment or training truth. Integrate owner auth and
persistence consent separately before exposing this through application APIs.
"""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from copy import deepcopy
import hashlib
import json
import math
import threading

from .contracts import integer


ROLES = frozenset(('human_verified', 'av_high_confidence', 'acoustic_match', 'backtracked_pseudo'))


def _name(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Invalid {field}')


def _hash(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Expected content SHA-256')


def _key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    event_id: str
    role: str
    content_sha256: str
    dependencies: tuple = ()
    reviewer_id: str | None = None
    profile_id: str | None = None

    def __post_init__(self):
        _name(self.evidence_id, 'evidence ID')
        _name(self.event_id, 'event ID')
        _hash(self.content_sha256)
        if self.role not in ROLES:
            raise ValueError('Unknown evidence role')
        deps = tuple(self.dependencies)
        if len(deps) != len(set(deps)) or self.evidence_id in deps:
            raise ValueError('Duplicate or cyclic evidence dependency')
        for dep in deps:
            _name(dep, 'dependency ID')
        object.__setattr__(self, 'dependencies', deps)
        if self.role == 'human_verified':
            _name(self.reviewer_id, 'human reviewer ID')
            _name(self.profile_id, 'human-verified source profile ID')


@dataclass(frozen=True)
class FrozenProfile:
    owner_id: str
    recording_id: str
    profile_id: str
    version: int
    encoder_version: str
    anchor_evidence_ids: tuple
    frozen_id: str


class EphemeralBacktrackingLedger:
    """A job-scoped append-only operation ledger; all methods are owner checked."""
    def __init__(self, *, owner_id, recording_id, job_id, sample_rate, sample_frames, max_operations=100000):
        for value, name in ((owner_id, 'owner'), (recording_id, 'recording'), (job_id, 'job')):
            _name(value, name)
        integer(sample_rate, 'sample rate', 1)
        integer(sample_frames, 'sample frames', 1)
        integer(max_operations, 'operation budget', 1)
        self.owner_id, self.recording_id, self.job_id = owner_id, recording_id, job_id
        self.sample_rate, self.sample_frames, self.max_operations = sample_rate, sample_frames, max_operations
        self._events, self._evidence, self._reverse = {}, {}, {}
        self._revoked, self._frozen, self._suggestions = set(), {}, {}
        self._revoked_frozen = set()
        self._deleted_profiles = set()
        self._states, self._operations = {}, []
        self._lock = threading.RLock()

    def _owner(self, owner_id):
        if owner_id != self.owner_id:
            raise PermissionError('Owner namespace mismatch')

    def _append(self, kind, **fields):
        if len(self._operations) >= self.max_operations:
            raise ValueError('Ephemeral ledger operation budget exceeded')
        previous = self._operations[-1]['operation_sha256'] if self._operations else None
        row = {'sequence': len(self._operations), 'kind': kind, 'previous_operation_sha256': previous,
               'timestamp': datetime.now(timezone.utc).isoformat(), **fields}
        row['operation_sha256'] = _key(row)
        self._operations.append(deepcopy(row))

    def register_event(self, owner_id, event_id, start_sample, end_sample, content_sha256):
        with self._lock:
            self._owner(owner_id)
            _name(event_id, 'event ID')
            _hash(content_sha256)
            integer(start_sample, 'event start')
            integer(end_sample, 'event end', 1)
            if not start_sample < end_sample <= self.sample_frames:
                raise ValueError('Event outside original sample clock')
            row = {'start_sample': start_sample, 'end_sample': end_sample, 'content_sha256': content_sha256}
            if event_id in self._events:
                if self._events[event_id] != row:
                    raise ValueError('Event ID cannot overwrite existing content or timing')
                return
            self._append('event_registered', event_id=event_id, **row)
            self._events[event_id] = row

    def register_evidence(self, owner_id, evidence):
        with self._lock:
            self._owner(owner_id)
            if not isinstance(evidence, Evidence) or evidence.event_id not in self._events:
                raise ValueError('Evidence requires a registered event')
            if evidence.content_sha256 != self._events[evidence.event_id]['content_sha256']:
                raise ValueError('Evidence content does not match the source event')
            if evidence.evidence_id in self._evidence:
                if self._evidence[evidence.evidence_id] != evidence:
                    raise ValueError('Evidence ID cannot be overwritten')
                return
            if any(dep not in self._evidence or dep in self._revoked for dep in evidence.dependencies):
                raise ValueError('Evidence depends on unknown/revoked evidence; cycles are forbidden')
            if evidence.profile_id in self._deleted_profiles:
                raise ValueError('Deleted profile evidence cannot be resurrected')
            if evidence.role == 'human_verified':
                known = self._verified_label(evidence.event_id)
                if known is not None and known != evidence.profile_id:
                    raise ValueError('Conflicting verified event identities must be resolved explicitly')
            if evidence.role == 'human_verified' and any(self._evidence[dep].role != 'human_verified' for dep in evidence.dependencies):
                raise ValueError('Pseudo evidence cannot become a trusted human anchor')
            self._append('evidence_registered', evidence=asdict(evidence))
            self._evidence[evidence.evidence_id] = evidence
            for dependency in evidence.dependencies:
                self._reverse.setdefault(dependency, set()).add(evidence.evidence_id)

    def freeze_profile(self, owner_id, profile_id, version, encoder_version, anchor_evidence_ids):
        with self._lock:
            self._owner(owner_id)
            _name(profile_id, 'profile ID')
            if profile_id in self._deleted_profiles:
                raise ValueError('Deleted profile cannot be frozen again')
            _name(encoder_version, 'encoder version')
            integer(version, 'profile version')
            anchors = tuple(sorted(anchor_evidence_ids))
            if not anchors or len(anchors) != len(set(anchors)):
                raise ValueError('Frozen profile needs distinct anchor evidence')
            hashes, intervals = set(), []
            for key in anchors:
                evidence = self._evidence.get(key)
                if evidence is None or key in self._revoked or evidence.role != 'human_verified':
                    raise ValueError('Only live human-verified evidence may anchor this frozen pass')
                if evidence.profile_id != profile_id:
                    raise ValueError('Anchor reviewer verified a different profile identity')
                if evidence.content_sha256 in hashes:
                    raise ValueError('Repeated waveform is not independent enrollment evidence')
                interval = self._events[evidence.event_id]
                if any(max(interval['start_sample'], a) < min(interval['end_sample'], b) for a,b in intervals):
                    raise ValueError('Overlapping source events are not independent anchors')
                intervals.append((interval['start_sample'], interval['end_sample']))
                hashes.add(evidence.content_sha256)
            values = [self.owner_id, self.recording_id, profile_id, version, encoder_version, anchors]
            frozen_id = 'frozen_' + _key(values)[:24]
            frozen = FrozenProfile(self.owner_id, self.recording_id, profile_id, version, encoder_version, anchors, frozen_id)
            same_version = [row for row in self._frozen.values() if row.profile_id == profile_id and row.version == version]
            if same_version and same_version[0] != frozen:
                raise ValueError('A profile version cannot silently replace its frozen encoder or anchors')
            if frozen_id not in self._frozen:
                self._append('profile_frozen', frozen=asdict(frozen), trust_status='exploratory_human_anchors_not_validated_encoder')
                self._frozen[frozen_id] = frozen
            return frozen

    def propose(self, owner_id, event_id, frozen_id, *, encoder_version, similarity,
                thresholds, visual_profile_id=None, online=False, dry_run=True):
        with self._lock:
            self._owner(owner_id)
            if type(online) is not bool or type(dry_run) is not bool:
                raise ValueError('Online and dry-run modes must be explicit booleans')
            frozen = self._frozen.get(frozen_id)
            if frozen is None or frozen_id in self._revoked_frozen or event_id not in self._events:
                raise ValueError('A registered event and frozen profile version are required')
            if encoder_version != frozen.encoder_version:
                raise ValueError('Encoder versions differ')
            if type(similarity) not in (int, float) or not math.isfinite(similarity) or not -1 <= similarity <= 1:
                raise ValueError('Expected finite cosine similarity, not probability')
            if not isinstance(thresholds, dict) or not thresholds:
                raise ValueError('Explicit threshold/version configuration is required')
            # Canonical serialization also rejects NaNs and mutable caller aliases.
            policy = json.loads(json.dumps(thresholds, sort_keys=True, allow_nan=False))
            event = self._events[event_id]
            for key in frozen.anchor_evidence_ids:
                evidence = self._evidence[key]
                anchor = self._events[evidence.event_id]
                if key in self._revoked:
                    raise ValueError('Frozen profile contains revoked evidence')
                if (evidence.event_id == event_id or evidence.content_sha256 == event['content_sha256']
                        or max(anchor['start_sample'],event['start_sample']) < min(anchor['end_sample'],event['end_sample'])):
                    raise ValueError('A source waveform cannot match/enroll itself')
                if online and anchor['end_sample'] > event['start_sample']:
                    raise ValueError('Online evaluation cannot use future anchor evidence')
            verified_label = self._verified_label(event_id)
            conflict = any(value is not None and value != frozen.profile_id
                           for value in (visual_profile_id, verified_label))
            facts = {'event_id': event_id, 'frozen_id': frozen_id, 'profile_id': frozen.profile_id,
                     'profile_version': frozen.version, 'encoder_version': encoder_version,
                     'similarity': similarity, 'thresholds': policy,
                     'evidence_ids': list(frozen.anchor_evidence_ids),
                     'old_label': self.current_label(owner_id, event_id), 'new_label': frozen.profile_id,
                     'visual_profile_id': visual_profile_id, 'label_source': 'backtracked_pseudo',
                     'enrollment_eligible': False, 'calibration_status': 'unvalidated',
                     'online': online, 'modality_conflict': conflict}
            # Mutable current display label is omitted from the repeated-pass key.
            identity = {key: value for key, value in facts.items() if key != 'old_label'}
            suggestion_id = 'suggest_' + _key(identity)[:24]
            if suggestion_id in self._suggestions:
                return self.suggestion(owner_id, suggestion_id)
            row = {'suggestion_id': suggestion_id, **facts,
                   'created_at': datetime.now(timezone.utc).isoformat(),
                   'state': 'modality_conflict' if conflict else 'pending_review'}
            if not dry_run:
                self._append('suggestion_proposed', suggestion=row)
                self._suggestions[suggestion_id] = row
                self._states[suggestion_id] = row['state']
            return deepcopy(row)

    def suggestion(self, owner_id, suggestion_id):
        with self._lock:
            self._owner(owner_id)
            row = self._suggestions[suggestion_id]
            return deepcopy({**row, 'state': self._states[suggestion_id]})

    def accept(self, owner_id, suggestion_id, *, reviewer_id):
        with self._lock:
            self._owner(owner_id)
            _name(reviewer_id, 'reviewer ID')
            row = self._suggestions[suggestion_id]
            state = self._states[suggestion_id]
            if state == 'accepted_provisional':
                return self.suggestion(owner_id, suggestion_id)
            if (state != 'pending_review' or row['frozen_id'] in self._revoked_frozen
                    or any(key in self._revoked for key in row['evidence_ids'])
                    or self._verified_label(row['event_id']) not in (None, row['new_label'])):
                raise ValueError('Conflicted, rejected or revoked suggestion cannot be accepted')
            self._append('suggestion_accepted', suggestion_id=suggestion_id, reviewer_id=reviewer_id,
                         label_source='backtracked_pseudo', enrollment_eligible=False)
            self._states[suggestion_id] = 'accepted_provisional'
            return self.suggestion(owner_id, suggestion_id)

    def rollback(self, owner_id, suggestion_id, *, reason):
        with self._lock:
            self._owner(owner_id)
            _name(reason, 'rollback reason')
            if suggestion_id not in self._suggestions:
                raise ValueError('Unknown suggestion')
            if self._states[suggestion_id] != 'rolled_back':
                self._append('suggestion_rolled_back', suggestion_id=suggestion_id, reason=reason)
                self._states[suggestion_id] = 'rolled_back'

    def frozen_profiles(self, owner_id):
        with self._lock:
            self._owner(owner_id)
            return tuple(self._frozen.values())

    def invalidate_sources(self, owner_id, *, evidence_ids=(), frozen_ids=(), reason):
        """Invalidate a whole profile change in one ledger operation and lock."""
        with self._lock:
            self._owner(owner_id)
            _name(reason, 'revocation reason')
            evidence_ids, frozen_ids = set(evidence_ids), set(frozen_ids)
            if evidence_ids - set(self._evidence) or frozen_ids - set(self._frozen):
                raise ValueError('Unknown evidence or frozen profile')
            revoked, pending = set(), list(evidence_ids)
            while pending:
                current = pending.pop()
                if current in revoked:
                    continue
                revoked.add(current)
                pending.extend(self._reverse.get(current, ()))
            affected = sorted(key for key, row in self._suggestions.items()
                              if revoked.intersection(row['evidence_ids']) or row['frozen_id'] in frozen_ids)
            if revoked <= self._revoked and frozen_ids <= self._revoked_frozen:
                return {'revoked_evidence_ids': sorted(revoked), 'invalidated_suggestion_ids': affected}
            self._append('sources_revoked', evidence_ids=sorted(revoked), frozen_ids=sorted(frozen_ids),
                         suggestion_ids=affected, reason=reason)
            self._revoked.update(revoked)
            self._revoked_frozen.update(frozen_ids)
            for key in affected:
                self._states[key] = 'invalidated'
            return {'revoked_evidence_ids': sorted(revoked), 'invalidated_suggestion_ids': affected}

    def revoke(self, owner_id, evidence_id, *, reason):
        return self.invalidate_sources(owner_id, evidence_ids=(evidence_id,), reason=reason)

    def revoke_profile(self, owner_id, profile_id, *, reason, version=None):
        with self._lock:
            self._owner(owner_id)
            _name(reason, 'profile revocation reason')
            if version is not None:
                integer(version, 'profile version')
            revoked = {key for key, value in self._frozen.items()
                       if value.profile_id == profile_id and (version is None or value.version == version)}
            affected = sorted(key for key, row in self._suggestions.items() if row['frozen_id'] in revoked)
            if revoked <= self._revoked_frozen:
                return {'revoked_frozen_ids': sorted(revoked), 'invalidated_suggestion_ids': affected}
            self._append('profile_versions_revoked', frozen_ids=sorted(revoked), suggestion_ids=affected, reason=reason)
            self._revoked_frozen.update(revoked)
            for key in affected:
                self._states[key] = 'invalidated'
            return {'revoked_frozen_ids': sorted(revoked), 'invalidated_suggestion_ids': affected}

    def delete_profile(self, owner_id, profile_id, *, reason):
        """Clear live labels/anchors atomically; retain only this job's audit history."""
        with self._lock:
            self._owner(owner_id)
            _name(profile_id, 'profile ID')
            _name(reason, 'profile deletion reason')
            revoked = set()
            pending = [key for key, row in self._evidence.items() if row.profile_id == profile_id]
            while pending:
                key = pending.pop()
                if key in revoked:
                    continue
                revoked.add(key)
                pending.extend(self._reverse.get(key, ()))
            frozen_ids = {key for key, row in self._frozen.items() if row.profile_id == profile_id
                          or revoked.intersection(row.anchor_evidence_ids)}
            suggestions = sorted(key for key, row in self._suggestions.items()
                                 if row['profile_id'] == profile_id or row['frozen_id'] in frozen_ids
                                 or revoked.intersection(row['evidence_ids']))
            if profile_id not in self._deleted_profiles:
                self._append('profile_deleted', profile_id=profile_id, evidence_ids=sorted(revoked),
                             frozen_ids=sorted(frozen_ids), suggestion_ids=suggestions, reason=reason)
                self._deleted_profiles.add(profile_id)
                self._revoked.update(revoked)
                self._revoked_frozen.update(frozen_ids)
                for key in suggestions:
                    self._states[key] = 'invalidated'
            return {'revoked_evidence_ids': sorted(revoked), 'invalidated_suggestion_ids': suggestions}

    def _verified_label(self, event_id):
        known = {value.profile_id for key, value in self._evidence.items()
                 if value.event_id == event_id and value.role == 'human_verified' and key not in self._revoked}
        if len(known) > 1:
            raise ValueError('Conflicting verified source labels')
        return next(iter(known), None)

    def current_label(self, owner_id, event_id):
        with self._lock:
            self._owner(owner_id)
            if event_id not in self._events:
                raise ValueError('Unknown event')
            verified = self._verified_label(event_id)
            if verified is not None:
                return verified
            label = None
            for operation in self._operations:
                if operation['kind'] == 'suggestion_accepted':
                    key = operation['suggestion_id']
                    row = self._suggestions[key]
                    if row['event_id'] == event_id and self._states[key] == 'accepted_provisional':
                        label = row['new_label']
            return label

    def history(self, owner_id):
        with self._lock:
            self._owner(owner_id)
            return deepcopy(self._operations)
