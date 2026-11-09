"""Synthetic vector/evidence fixtures only; no acoustic identity accuracy claim."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import threading
import unittest

from backend.audio_visual.profiles import (
    AcousticObservation, Anchor, AnchorQuality, EncoderSpec, EnrollmentPolicy,
    EphemeralProfileStore, MatchingPolicy, ProfileError, ProfileNotFound,
    RecordingScope, VersionConflict,
)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


SPEC = EncoderSpec(sha('fixture-encoder'), 'fixture-v1', 'original-pcm-v1', 2)
CLEAN = AnchorQuality(single_source=True, clean_audio=True, clipped_audio=False, modality_conflict=False)
RECORDINGS = (RecordingScope('rec-a', 'owner-a', 'session-a', sha('source-a')),
              RecordingScope('rec-b', 'owner-a', 'session-b', sha('source-b')),
              RecordingScope('rec-a-copy', 'owner-a', 'session-a', sha('source-a')),
              RecordingScope('rec-other', 'owner-b', 'session-other', sha('source-other')))
POLICY = MatchingPolicy(.8, .05, min_independent_events=2)


def observation(index, *, recording='rec-a', vector=(1., 0.), call_type='bark'):
    scope = next(row for row in RECORDINGS if row.recording_id == recording)
    return AcousticObservation(scope.owner_id, scope.recording_id, scope.session_id,
        f'event-{recording}-{index}', scope.source_sha256, sha(f'waveform-{recording}-{index}'),
        index * 100, index * 100 + 80, 1000, 'dog', call_type, SPEC, vector, CLEAN)


def anchor(index, *, role='human_verified', **kwargs):
    obs = observation(index, **kwargs)
    return Anchor(f'anchor-{obs.recording_id}-{index}', obs, role,
                  f'evidence-{obs.recording_id}-{index}',
                  'human-reviewer' if role == 'human_verified' else None)


def store(consent=None, **kwargs):
    return EphemeralProfileStore('job-fixture', RECORDINGS, cross_recording_consent_id=consent, **kwargs)


def create(bank, profile='pet-a', *, owner='owner-a', recording='rec-a', spec=SPEC):
    return bank.create_profile(owner, profile, 'dog', recording, spec, reason='explicit fixture initialization')


def enroll(bank, value, profile='pet-a', owner='owner-a'):
    return bank.enroll(owner, profile, value, expected_version=bank.snapshot(owner, profile).version,
                       reason='directly reviewed fixture event')


class EnrollmentTests(unittest.TestCase):
    def test_explicit_job_scopes_and_immutable_snapshots(self):
        bank = store()
        initial = create(bank)
        first = enroll(bank, anchor(0))
        self.assertEqual(initial.version, 0)
        self.assertEqual(initial.anchors, ())
        self.assertEqual(first.version, 1)
        self.assertEqual(first.added_anchor_ids, ('anchor-rec-a-0',))
        self.assertEqual(first.previous_revision_id, initial.revision_id)
        self.assertEqual(first.storage_scope, 'job_ephemeral_memory_only')
        with self.assertRaises(FrozenInstanceError):
            first.version = 7
        with self.assertRaises(TypeError):
            bank.recordings['rec-a'] = RECORDINGS[1]
        self.assertTrue(first.anchors[0].trusted_anchor)
        self.assertFalse(first.banks[0].trusted_for_identity)

    def test_human_reviewer_and_direct_evidence_required(self):
        bank = store()
        create(bank)
        bad = replace(anchor(0), reviewer_id=None)
        self.assertFalse(bad.trusted_anchor)
        with self.assertRaisesRegex(ProfileError, 'reviewer'):
            enroll(bank, bad)
        for role in ('acoustic_match', 'backtracked_pseudo'):
            with self.subTest(role=role), self.assertRaisesRegex(ProfileError, 'cannot enroll'):
                enroll(bank, anchor(0, role=role))
        for dependencies in (('acoustic-match-event',), ('evidence-rec-a-0',)):
            with self.subTest(dependencies=dependencies), self.assertRaisesRegex(ProfileError, 'cannot enroll'):
                enroll(bank, replace(anchor(0), dependency_evidence_ids=dependencies))
        self.assertEqual(bank.snapshot('owner-a', 'pet-a').version, 0)

    def test_av_observations_stay_provisional_and_do_not_change_human_prototypes(self):
        bank = store()
        create(bank)
        for index in range(6):
            revision = enroll(bank, anchor(index, role='av_high_confidence', vector=(0., 1.)))
        av_bank = revision.banks[0]
        self.assertEqual(av_bank.enrollment_status, 'provisional')
        self.assertEqual(av_bank.independent_human_observations, 0)
        self.assertIsNone(av_bank.prototype)
        revision = enroll(bank, anchor(10, vector=(1., 0.)))
        self.assertEqual(revision.banks[0].prototype, (1., 0.))
        self.assertEqual(revision.banks[0].human_verified_anchor_ids, ('anchor-rec-a-10',))
        self.assertTrue(all(not row.trusted_anchor for row in revision.anchors if row.label_source == 'av_high_confidence'))

    def test_provisional_candidate_and_diverse_five_only_eligible_for_validation(self):
        bank = store(consent='fixture-explicit-cross-recording-consent')
        create(bank)
        statuses = []
        for index in range(5):
            revision = enroll(bank, anchor(index, recording='rec-a' if index < 3 else 'rec-b'))
            statuses.append(revision.banks[0].enrollment_status)
        self.assertEqual(statuses, ['provisional', 'provisional', 'candidate', 'candidate', 'eligible_for_validation'])
        self.assertEqual(revision.banks[0].distinct_sessions, 2)
        self.assertEqual(revision.banks[0].distinct_recordings, 2)
        self.assertFalse(revision.banks[0].trusted_for_identity)
        same_video = store()
        create(same_video)
        for index in range(5):
            revision = enroll(same_video, anchor(index))
        self.assertEqual(revision.banks[0].enrollment_status, 'candidate')
        self.assertEqual(revision.banks[0].distinct_sessions, 1)

    def test_mixtures_clipping_separation_missing_quality_and_conflict_rejected(self):
        changes = ({'single_source': False}, {'single_source': None}, {'clean_audio': False},
                   {'clipped_audio': True}, {'clipped_audio': None}, {'separated_audio': True},
                   {'modality_conflict': True})
        for change in changes:
            bank = store()
            create(bank)
            value = anchor(0)
            bad = replace(value, observation=replace(value.observation, quality=replace(CLEAN, **change)))
            with self.subTest(change=change), self.assertRaises(ProfileError):
                enroll(bank, bad)
            self.assertEqual(bank.snapshot('owner-a', 'pet-a').anchors, ())

    def test_duplicate_content_events_overlap_and_recording_copy_cannot_inflate(self):
        bank = store(consent='fixture-explicit-cross-recording-consent')
        create(bank)
        first = anchor(0)
        enroll(bank, first)
        candidates = [replace(anchor(1), observation=replace(observation(1), content_sha256=first.observation.content_sha256)),
                      replace(anchor(1), observation=replace(observation(1), event_id=first.observation.event_id)),
                      replace(anchor(1), observation=replace(observation(1), start_sample=40, end_sample=120)),
                      anchor(0, recording='rec-a-copy')]
        for duplicate in candidates:
            with self.subTest(duplicate=duplicate.anchor_id), self.assertRaisesRegex(ProfileError, 'inflate independence'):
                enroll(bank, duplicate)
        create(bank, 'pet-b')
        with self.assertRaisesRegex(ProfileError, 'inflate independence'):
            enroll(bank, replace(first, anchor_id='new-id', evidence_id='new-evidence'), profile='pet-b')

    def test_source_session_encoder_and_dimension_cannot_silently_change(self):
        bank = store()
        create(bank)
        value = anchor(0)
        for change in ({'session_id': 'fake-independent-session'}, {'source_sha256': sha('other source')},
                       {'encoder': replace(SPEC, encoder_version='stale-v0')}, {'species': 'cat'}):
            with self.subTest(change=change), self.assertRaises(ProfileError):
                enroll(bank, replace(value, observation=replace(value.observation, **change)))
        for vector in ((float('nan'), 0.), (float('inf'), 0.), (0., 0.), (True, 0.), (1.,)):
            with self.subTest(vector=vector), self.assertRaises(ProfileError):
                replace(value.observation, embedding=vector)
        with self.assertRaises(ProfileError):
            replace(SPEC, encoder_sha256='not-a-hash')

    def test_cross_recording_default_denied_and_owner_namespace_isolated(self):
        bank = store()
        create(bank)
        with self.assertRaisesRegex(ProfileError, 'explicit consent'):
            enroll(bank, anchor(0, recording='rec-b'))
        create(bank, owner='owner-b', recording='rec-other')
        enroll(bank, anchor(0, recording='rec-other'), owner='owner-b')
        self.assertEqual(bank.snapshot('owner-a', 'pet-a').anchors, ())
        self.assertEqual(len(bank.list_profiles('owner-b')), 1)
        with self.assertRaises(ProfileNotFound):
            bank.snapshot('third-owner', 'pet-a')
        with self.assertRaises(ProfileError):
            enroll(bank, anchor(1, recording='rec-other'))
        with self.assertRaises(ProfileError):
            bank.match('owner-a', [observation(10, recording='rec-other')], POLICY)

    def test_cas_concurrent_writers_do_not_lose_updates(self):
        bank = store()
        create(bank)
        enroll(bank, anchor(0))
        barrier = threading.Barrier(2)
        def publish(index):
            barrier.wait(timeout=5)
            try:
                bank.enroll('owner-a', 'pet-a', anchor(index), expected_version=1, reason='concurrent fixture')
                return 'committed'
            except VersionConflict:
                return 'version_conflict'
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(publish, i) for i in (1, 2)]
            results = [future.result(timeout=10) for future in futures]
        self.assertEqual(sorted(results), ['committed', 'version_conflict'])
        current = bank.snapshot('owner-a', 'pet-a')
        self.assertEqual(current.version, 2)
        self.assertEqual(len(current.anchors), 2)

    def test_removal_invalidates_evidence_and_historical_versions(self):
        bank = store()
        create(bank)
        one = enroll(bank, anchor(0))
        two = enroll(bank, anchor(1))
        revision = bank.remove_anchor('owner-a', 'pet-a', 'anchor-rec-a-0', expected_version=2,
                                      reason='incorrect direct anchor revoked')
        self.assertEqual(revision.removed_anchor_ids, ('anchor-rec-a-0',))
        self.assertEqual(revision.revoked_evidence_ids, ('evidence-rec-a-0',))
        self.assertEqual(set(revision.revoked_revision_ids), {one.revision_id, two.revision_id})
        self.assertFalse(bank.is_revision_active('owner-a', 'pet-a', 1))
        self.assertFalse(bank.is_revision_active('owner-a', 'pet-a', 2))
        self.assertTrue(bank.is_revision_active('owner-a', 'pet-a', 3))
        with self.assertRaisesRegex(ProfileError, 'revoked'):
            bank.match('owner-a', [observation(20), observation(21)], POLICY, frozen_versions={'pet-a': 1})
        with self.assertRaises(ProfileError):
            bank.rollback('owner-a', 'pet-a', 1, expected_version=3, reason='must not resurrect bad anchor')

    def test_rollback_creates_revision_and_never_reuses_ledger_ids(self):
        bank = store()
        create(bank)
        old = enroll(bank, anchor(0))
        enroll(bank, anchor(1))
        rolled = bank.rollback('owner-a', 'pet-a', 1, expected_version=2, reason='undo second enrollment')
        self.assertEqual(rolled.version, 3)
        self.assertEqual(rolled.anchors, old.anchors)
        self.assertEqual(rolled.removed_anchor_ids, ('anchor-rec-a-1',))
        self.assertTrue(bank.is_revision_active('owner-a', 'pet-a', 1))
        with self.assertRaises(ProfileError):
            enroll(bank, anchor(1))
        with self.assertRaises(ProfileError):
            bank.rollback('owner-a', 'pet-a', 2, expected_version=3, reason='revoked version blocked')

    def test_deletion_purges_store_vectors_and_revokes_frozen_revisions(self):
        bank = store()
        create(bank)
        first = enroll(bank, anchor(0))
        removed = bank.delete_profile('owner-a', 'pet-a', expected_version=1, reason='owner deletion')
        self.assertIn(first.revision_id, removed.revoked_revision_ids)
        self.assertEqual(removed.revoked_anchor_ids, ('anchor-rec-a-0',))
        self.assertEqual(bank.list_profiles('owner-a'), ())
        self.assertFalse(bank.is_revision_active('owner-a', 'pet-a', 1))
        with self.assertRaises(ProfileNotFound):
            bank.snapshot('owner-a', 'pet-a')
        with self.assertRaises(ProfileError):
            create(bank)
        create(bank, 'new-profile')
        with self.assertRaisesRegex(ProfileError, 'IDs cannot be reused'):
            enroll(bank, anchor(0), profile='new-profile')

    def test_budget_and_invalid_reason_fail_without_partial_revision(self):
        bank = store(max_revisions=1)
        create(bank)
        with self.assertRaisesRegex(ProfileError, 'revision budget'):
            enroll(bank, anchor(0))
        self.assertEqual(bank.snapshot('owner-a', 'pet-a').version, 0)
        with self.assertRaises(ProfileError):
            bank.create_profile('owner-a', 'new', 'dog', 'rec-a', SPEC, reason='')
        self.assertEqual(len(bank.list_profiles('owner-a')), 1)
        with self.assertRaises(ValueError):
            replace(EnrollmentPolicy(), min_validation_anchors=4)


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.bank = store()
        create(self.bank)
        enroll(self.bank, anchor(0))
        create(self.bank, 'pet-b')
        enroll(self.bank, anchor(1, vector=(0., 1.)), profile='pet-b')

    def test_hypothesis_is_not_assignment_or_enrollment(self):
        before = self.bank.snapshot('owner-a', 'pet-a')
        result = self.bank.match('owner-a', [observation(20), observation(21)], POLICY)
        self.assertEqual(result['status'], 'experimental_hypothesis')
        self.assertEqual(result['suggested_profile_id'], 'pet-a')
        self.assertIsNone(result['assigned_profile_id'])
        self.assertEqual(result['evidence_ids'], ['evidence-rec-a-0'])
        self.assertEqual(result['ranked_profiles'][0]['profile_version'], before.version)
        self.assertEqual(result['score_semantics'], 'cosine_similarity_not_identity_probability')
        self.assertEqual(self.bank.snapshot('owner-a', 'pet-a'), before)
        with self.assertRaises(ProfileError):
            enroll(self.bank, anchor(20, role='acoustic_match'))

    def test_unknown_rejection_and_runner_up_margin(self):
        result = self.bank.match('owner-a', [observation(20, vector=(-1., 0.)), observation(21, vector=(-1., 0.))], POLICY)
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['reason'], 'below_unknown_rejection_threshold')
        create(self.bank, 'pet-close')
        enroll(self.bank, anchor(2, vector=(.999, .001)), profile='pet-close')
        result = self.bank.match('owner-a', [observation(20), observation(21)], POLICY)
        self.assertEqual(result['status'], 'ambiguous')
        self.assertIsNone(result['suggested_profile_id'])

    def test_single_or_duplicate_queries_do_not_inflate_independence(self):
        result = self.bank.match('owner-a', [observation(20)], POLICY)
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['reason'], 'insufficient_independent_query_events')
        with self.assertRaisesRegex(ProfileError, 'independent evidence'):
            self.bank.match('owner-a', [observation(20), replace(observation(21), content_sha256=observation(20).content_sha256)], POLICY)
        with self.assertRaises(ProfileError):
            self.bank.match('owner-a', [observation(20), replace(observation(21), start_sample=2040)], POLICY)
        result = self.bank.match('owner-a', [observation(0), observation(20)], POLICY)
        self.assertEqual(result['reason'], 'query_is_enrollment_evidence')

    def test_call_type_banks_cannot_mix_and_stale_encoder_abstains(self):
        enroll(self.bank, anchor(2, call_type='whine', vector=(0., 1.)))
        result = self.bank.match('owner-a', [observation(20, call_type='whine'), observation(21, call_type='whine')], POLICY)
        self.assertEqual(result['status'], 'unknown')
        with self.assertRaises(ProfileError):
            self.bank.match('owner-a', [observation(20), observation(21, call_type='whine')], POLICY)
        stale = replace(SPEC, encoder_sha256=sha('new incompatible encoder'))
        result = self.bank.match('owner-a', [replace(observation(i), encoder=stale) for i in (20, 21)], POLICY)
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['reason'], 'incompatible_encoder')

    def test_modality_conflict_and_low_quality_never_assign(self):
        result = self.bank.match('owner-a', [observation(20), observation(21)], POLICY, visual_profile_id='pet-b')
        self.assertEqual(result['status'], 'modality_conflict')
        self.assertIsNone(result['suggested_profile_id'])
        conflicting = replace(observation(20), quality=replace(CLEAN, modality_conflict=True))
        self.assertEqual(self.bank.match('owner-a', [conflicting, observation(21)], POLICY)['status'], 'modality_conflict')
        clipped = replace(observation(20), quality=replace(CLEAN, clipped_audio=True))
        result = self.bank.match('owner-a', [clipped, observation(21)], POLICY)
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['reason'], 'query_quality_rejected')

    def test_cross_recording_matching_requires_explicit_consent(self):
        result = self.bank.match('owner-a', [observation(20, recording='rec-b'), observation(21, recording='rec-b')], POLICY)
        self.assertEqual(result['status'], 'unknown')
        with self.assertRaisesRegex(ProfileError, 'explicit consent'):
            self.bank.match('owner-a', [observation(20), observation(21, recording='rec-b')], POLICY)

    def test_frozen_matching_does_not_consult_future_enrollment_vectors(self):
        queries = [observation(20), observation(21)]
        versions = {'pet-a': 1}
        before = self.bank.match('owner-a', queries, POLICY, frozen_versions=versions)
        enroll(self.bank, anchor(20))
        # Latest-bank self-matching is excluded, but the frozen earlier profile
        # must not learn that this event becomes an anchor in a later pass.
        latest = self.bank.match('owner-a', queries, POLICY)
        self.assertEqual(latest['reason'], 'query_is_enrollment_evidence')
        after = self.bank.match('owner-a', queries, POLICY, frozen_versions=versions)
        self.assertEqual(after, before)
        self.assertEqual(after['status'], 'experimental_hypothesis')

    def test_provisional_av_banks_are_not_scoring_shortcuts(self):
        bank = store()
        create(bank)
        enroll(bank, anchor(0, role='av_high_confidence'))
        result = bank.match('owner-a', [observation(20), observation(21)], POLICY)
        self.assertEqual(result['status'], 'unknown')
        self.assertEqual(result['reason'], 'no_eligible_independent_bank')


if __name__ == '__main__':
    unittest.main()
