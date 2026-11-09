from dataclasses import replace
import hashlib
import unittest

from backend.audio_visual.backtracking import Evidence, EphemeralBacktrackingLedger


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class BacktrackingTests(unittest.TestCase):
    def setUp(self):
        self.ledger = EphemeralBacktrackingLedger(owner_id='owner', recording_id='recording',
                    job_id='job', sample_rate=1000, sample_frames=10000)
        for key, start in [('anchor', 3000), ('query', 1000), ('later', 7000)]:
            self.ledger.register_event('owner', key, start, start+500, digest(key))
        self.anchor = Evidence('evidence_anchor', 'anchor', 'human_verified', digest('anchor'),
                               reviewer_id='reviewer', profile_id='pet_a')
        self.ledger.register_evidence('owner', self.anchor)
        self.frozen = self.ledger.freeze_profile('owner', 'pet_a', 1, 'encoder_hash_v1', ['evidence_anchor'])

    def propose(self, **changes):
        kwargs = dict(encoder_version='encoder_hash_v1', similarity=.9,
                      thresholds={'version': 'exploratory_v1', 'similarity': .8}, dry_run=False)
        kwargs.update(changes)
        return self.ledger.propose('owner', 'query', self.frozen.frozen_id, **kwargs)

    def test_dry_run_accept_rollback_and_idempotent_frozen_pass(self):
        count = len(self.ledger.history('owner'))
        dry = self.propose(dry_run=True)
        self.assertEqual(len(self.ledger.history('owner')), count)
        real = self.propose()
        self.assertEqual(dry['suggestion_id'], real['suggestion_id'])
        self.ledger.accept('owner', real['suggestion_id'], reviewer_id='reviewer')
        self.assertEqual(self.ledger.current_label('owner', 'query'), 'pet_a')
        count = len(self.ledger.history('owner'))
        again = self.propose()
        self.assertEqual(again['state'], 'accepted_provisional')
        self.assertEqual(len(self.ledger.history('owner')), count)
        self.assertFalse(again['enrollment_eligible'])
        self.assertEqual(again['label_source'], 'backtracked_pseudo')
        self.ledger.rollback('owner', real['suggestion_id'], reason='owner correction')
        self.assertIsNone(self.ledger.current_label('owner', 'query'))
        self.assertEqual(self.ledger.current_label('owner', 'anchor'), 'pet_a')

    def test_bad_anchor_cascades_and_clears_all_dependent_accepted_labels(self):
        # A trusted derivative still depends on its source review and is revoked too.
        derived = Evidence('derived', 'later', 'human_verified', digest('later'),
                           dependencies=('evidence_anchor',), reviewer_id='reviewer', profile_id='pet_a')
        self.ledger.register_evidence('owner', derived)
        frozen = self.ledger.freeze_profile('owner', 'pet_a', 2, 'encoder_hash_v1', ['derived'])
        one = self.propose()
        two = self.ledger.propose('owner', 'query', frozen.frozen_id, encoder_version='encoder_hash_v1',
                                 similarity=.91, thresholds={'version':'v2'}, dry_run=False)
        for row in (one, two):
            self.ledger.accept('owner', row['suggestion_id'], reviewer_id='reviewer')
        result = self.ledger.revoke('owner', 'evidence_anchor', reason='incorrect human anchor')
        self.assertEqual(set(result['revoked_evidence_ids']), {'evidence_anchor', 'derived'})
        self.assertEqual(len(result['invalidated_suggestion_ids']), 2)
        self.assertIsNone(self.ledger.current_label('owner', 'query'))
        for row in (one, two):
            self.assertEqual(self.ledger.suggestion('owner', row['suggestion_id'])['state'], 'invalidated')
            with self.assertRaises(ValueError):
                self.ledger.accept('owner', row['suggestion_id'], reviewer_id='reviewer')
        with self.assertRaises(ValueError):
            self.propose()

    def test_version_revocation_preserves_original_human_evidence(self):
        row = self.propose()
        self.ledger.accept('owner', row['suggestion_id'], reviewer_id='reviewer')
        self.ledger.revoke_profile('owner', 'pet_a', reason='profile deleted')
        self.assertIsNone(self.ledger.current_label('owner', 'query'))
        self.assertEqual(self.ledger.current_label('owner', 'anchor'), 'pet_a')
        with self.assertRaises(ValueError):
            self.propose()

    def test_profile_deletion_clears_all_live_labels_and_blocks_resurrection(self):
        row = self.propose()
        self.ledger.accept('owner', row['suggestion_id'], reviewer_id='reviewer')
        result = self.ledger.delete_profile('owner', 'pet_a', reason='owner deletion')
        self.assertEqual(result['revoked_evidence_ids'], ['evidence_anchor'])
        self.assertIsNone(self.ledger.current_label('owner', 'anchor'))
        self.assertIsNone(self.ledger.current_label('owner', 'query'))
        with self.assertRaises(ValueError):
            self.ledger.freeze_profile('owner', 'pet_a', 2, 'encoder_hash_v1', ['evidence_anchor'])
        with self.assertRaises(ValueError):
            self.ledger.register_evidence('owner', replace(self.anchor, evidence_id='new_anchor'))
        self.assertEqual(self.ledger.history('owner')[-1]['kind'], 'profile_deleted')

    def test_pseudo_labels_cannot_enroll_or_launder_into_human_anchors(self):
        pseudo = Evidence('pseudo', 'query', 'backtracked_pseudo', digest('query'), dependencies=('evidence_anchor',))
        self.ledger.register_evidence('owner', pseudo)
        with self.assertRaises(ValueError):
            self.ledger.freeze_profile('owner', 'pet_a', 2, 'encoder_hash_v1', ['pseudo'])
        with self.assertRaises(ValueError):
            self.ledger.register_evidence('owner', Evidence('laundered', 'query', 'human_verified', digest('query'),
                    dependencies=('pseudo',), reviewer_id='reviewer', profile_id='pet_a'))
        with self.assertRaises(ValueError):
            self.ledger.register_evidence('owner', Evidence('cycle', 'query', 'acoustic_match', digest('query'), dependencies=('cycle',)))

    def test_future_labels_self_matching_conflicts_and_wrong_owner_rejected(self):
        with self.assertRaises(ValueError):
            self.propose(online=True)
        with self.assertRaises(ValueError):
            self.ledger.propose('owner', 'anchor', self.frozen.frozen_id, encoder_version='encoder_hash_v1', similarity=.99,
                                thresholds={'version':'v1'}, dry_run=False)
        conflict = self.propose(visual_profile_id='pet_b')
        self.assertEqual(conflict['state'], 'modality_conflict')
        with self.assertRaises(ValueError):
            self.ledger.accept('owner', conflict['suggestion_id'], reviewer_id='reviewer')
        with self.assertRaises(PermissionError):
            self.ledger.history('other_owner')
        with self.assertRaises(ValueError):
            self.propose(encoder_version='incompatible')
        with self.assertRaises(ValueError):
            self.ledger.freeze_profile('owner', 'pet_b', 1, 'encoder_hash_v1', ['evidence_anchor'])

    def test_overlapping_waveform_views_and_boolean_modes_cannot_bypass_policy(self):
        self.ledger.register_event('owner', 'overlap', 3100, 3400, digest('overlap'))
        with self.assertRaisesRegex(ValueError, 'itself'):
            self.ledger.propose('owner', 'overlap', self.frozen.frozen_id, encoder_version='encoder_hash_v1',
                                similarity=.99, thresholds={'version':'v1'}, dry_run=False)
        second = Evidence('overlap_anchor', 'overlap', 'human_verified', digest('overlap'),
                          reviewer_id='reviewer', profile_id='pet_a')
        self.ledger.register_evidence('owner', second)
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            self.ledger.freeze_profile('owner', 'pet_a', 2, 'encoder_hash_v1', ['evidence_anchor','overlap_anchor'])
        with self.assertRaises(ValueError):
            self.propose(dry_run='false')
        self.ledger.revoke_profile('owner','pet_a',reason='revoke')
        count = len(self.ledger.history('owner'))
        self.ledger.revoke_profile('owner','pet_a',reason='retry same revocation')
        self.assertEqual(len(self.ledger.history('owner')),count)

    def test_history_snapshots_are_isolated_and_chained(self):
        row = self.propose()
        history = self.ledger.history('owner')
        history[-1]['suggestion']['new_label'] = 'tampered'
        self.assertEqual(self.ledger.suggestion('owner', row['suggestion_id'])['new_label'], 'pet_a')
        actual = self.ledger.history('owner')
        for before, after in zip(actual, actual[1:]):
            self.assertEqual(after['previous_operation_sha256'], before['operation_sha256'])


if __name__ == '__main__':
    unittest.main()
