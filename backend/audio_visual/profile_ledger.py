"""Glue for ephemeral profile snapshots and frozen-pass suggestion provenance.

No persistent data or API is exposed. A future owner-authenticated job controller
must hold its transaction lock across profile mutation and reconciliation. Ledger
invalidation itself is atomic; no cross-store persistent transaction is claimed.
"""
from dataclasses import asdict
import hashlib
import json

from .backtracking import Evidence
from .profiles import ProfileRevocation


def encoder_token(spec):
    return 'encoder_' + hashlib.sha256(json.dumps(asdict(spec), sort_keys=True).encode()).hexdigest()


def _scope(ledger, store, owner_id, profile_id, version=None):
    if store.job_id != ledger.job_id or owner_id != ledger.owner_id:
        raise PermissionError('Profile store and event ledger use different owner/job scopes')
    revision = store.snapshot(owner_id, profile_id, version)
    if revision.recording_id != ledger.recording_id:
        raise ValueError('Initial backtracking is restricted to one recording')
    if not store.is_revision_active(owner_id, profile_id, revision.version):
        raise ValueError('Cannot freeze a revoked profile revision')
    return revision


def freeze_profile_revision(ledger, store, owner_id, profile_id, version=None):
    revision = _scope(ledger, store, owner_id, profile_id, version)
    anchors = tuple(a for a in revision.anchors if a.trusted_anchor)
    if not anchors:
        raise ValueError('A frozen pass requires direct human-verified anchors')
    # Validate the entire source clock before registering any records.
    for anchor in anchors:
        obs = anchor.observation
        if (obs.recording_id != ledger.recording_id or obs.owner_id != ledger.owner_id
                or obs.sample_rate != ledger.sample_rate or obs.end_sample > ledger.sample_frames):
            raise ValueError('Anchor uses another recording/owner/original sample clock')
    for anchor in anchors:
        obs = anchor.observation
        ledger.register_event(owner_id, obs.event_id, obs.start_sample, obs.end_sample, obs.content_sha256)
        ledger.register_evidence(owner_id, Evidence(anchor.evidence_id, obs.event_id, 'human_verified',
            obs.content_sha256, reviewer_id=anchor.reviewer_id, profile_id=profile_id))
    return ledger.freeze_profile(owner_id, profile_id, revision.version, encoder_token(revision.encoder),
                                 tuple(anchor.evidence_id for anchor in anchors))


def reconcile_profile_change(ledger, store, change):
    if change.job_id != ledger.job_id or change.owner_id != ledger.owner_id or store.job_id != ledger.job_id:
        raise PermissionError('Profile change belongs to another owner/job ledger')
    if isinstance(change, ProfileRevocation):
        return ledger.delete_profile(change.owner_id, change.profile_id, reason=change.reason)
    frozen = tuple(row for row in ledger.frozen_profiles(change.owner_id) if row.profile_id == change.profile_id)
    known_anchors = {key for row in frozen for key in row.anchor_evidence_ids}
    removed = set(change.revoked_evidence_ids) & known_anchors
    revoked = {row.frozen_id for row in frozen if not store.is_revision_active(change.owner_id, row.profile_id, row.version)}
    return ledger.invalidate_sources(change.owner_id, evidence_ids=removed, frozen_ids=revoked, reason=change.reason)
