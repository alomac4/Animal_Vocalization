import hashlib
import unittest

from backend.audio_visual.backtracking import EphemeralBacktrackingLedger
from backend.audio_visual.profile_ledger import freeze_profile_revision, reconcile_profile_change, encoder_token
from backend.audio_visual.profiles import (RecordingScope, EncoderSpec, AnchorQuality, AcousticObservation,
    Anchor, EphemeralProfileStore, MatchingPolicy)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


class ProfileLedgerTests(unittest.TestCase):
    def setUp(self):
        self.owner, self.pid = 'owner', 'pet'
        self.spec = EncoderSpec(sha('encoder'), 'v1', 'original-pcm-v1', 2)
        self.scope = RecordingScope('recording', 'owner', 'session', sha('source'))
        self.store = EphemeralProfileStore('job', (self.scope,))
        self.store.create_profile('owner', 'pet', 'dog', 'recording', self.spec, reason='fixture create')
        self.ledger = EphemeralBacktrackingLedger(owner_id='owner', recording_id='recording', job_id='job',
                                                  sample_rate=1000, sample_frames=10000)
        self.anchor = self.observation(1)
        self.store.enroll('owner', 'pet', Anchor('anchor', self.anchor, 'human_verified', 'evidence', 'reviewer'),
                          expected_version=0, reason='fixture directly reviewed')

    def observation(self, index):
        return AcousticObservation('owner', 'recording', 'session', 'event_'+str(index), sha('source'),
            sha('wave_'+str(index)), index*1000, index*1000+500, 1000, 'dog', 'bark', self.spec, (1.,0.),
            AnchorQuality(single_source=True, clean_audio=True, clipped_audio=False, modality_conflict=False))

    def pending(self):
        frozen = freeze_profile_revision(self.ledger, self.store, 'owner', 'pet')
        query = self.observation(5)
        self.ledger.register_event('owner', query.event_id, query.start_sample, query.end_sample, query.content_sha256)
        row = self.ledger.propose('owner', query.event_id, frozen.frozen_id, encoder_version=encoder_token(self.spec),
                                 similarity=.95, thresholds={'policy':'fixture unvalidated'}, dry_run=False)
        self.ledger.accept('owner', row['suggestion_id'], reviewer_id='reviewer')
        return query, row

    def test_frozen_profile_removal_invalidates_real_store_dependent_labels(self):
        query, row = self.pending()
        self.assertEqual(self.ledger.current_label('owner', query.event_id), 'pet')
        change = self.store.remove_anchor('owner', 'pet', 'anchor', expected_version=1, reason='bad anchor')
        result = reconcile_profile_change(self.ledger, self.store, change)
        self.assertIn(row['suggestion_id'], result['invalidated_suggestion_ids'])
        self.assertIsNone(self.ledger.current_label('owner', query.event_id))
        with self.assertRaises(ValueError):
            self.ledger.accept('owner', row['suggestion_id'], reviewer_id='reviewer')

    def test_real_profile_deletion_removes_vectors_and_all_live_ledger_labels(self):
        query, row = self.pending()
        change = self.store.delete_profile('owner', 'pet', expected_version=1, reason='owner deletion')
        reconcile_profile_change(self.ledger, self.store, change)
        self.assertIsNone(self.ledger.current_label('owner', query.event_id))
        self.assertIsNone(self.ledger.current_label('owner', self.anchor.event_id))
        self.assertEqual(self.ledger.suggestion('owner', row['suggestion_id'])['state'], 'invalidated')

    def test_matching_hypotheses_do_not_mutate_or_enroll_frozen_profiles(self):
        revision = self.store.snapshot('owner', 'pet')
        frozen = freeze_profile_revision(self.ledger, self.store, 'owner', 'pet')
        result = self.store.match('owner', [self.observation(5), self.observation(6)], MatchingPolicy(.9,.05),
                                  frozen_versions={'pet': revision.version})
        self.assertEqual(result['status'], 'experimental_hypothesis')
        self.assertIsNone(result['assigned_profile_id'])
        self.assertFalse(result['eligible_for_enrollment'])
        self.assertEqual(self.store.snapshot('owner','pet'), revision)
        self.assertEqual(frozen.version, revision.version)

    def test_other_job_and_encoder_preprocessing_are_not_aliases(self):
        wrong = EphemeralBacktrackingLedger(owner_id='owner', recording_id='recording', job_id='other',
                                             sample_rate=1000, sample_frames=10000)
        with self.assertRaises(PermissionError):
            freeze_profile_revision(wrong, self.store, 'owner', 'pet')
        different = EncoderSpec(self.spec.encoder_sha256, 'v1', 'different-preprocessing', 2)
        self.assertNotEqual(encoder_token(self.spec), encoder_token(different))


if __name__ == '__main__':
    unittest.main()
