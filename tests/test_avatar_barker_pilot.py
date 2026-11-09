import unittest
import numpy as np
from scripts.prepare_avatar_barker_features import descriptor, iou, source_partition
from scripts.train_avatar_barker_pilot import evaluate_frames


class AvatarBarkerPilotTests(unittest.TestCase):
    def test_explored_source_stays_train_and_partitions_are_disjoint(self):
        sources={'i86L3VY3NSg',*[f'source_{i}' for i in range(8)]}
        first=source_partition(sources)
        self.assertEqual(first,source_partition(set(reversed(sorted(sources)))))
        self.assertEqual(first['i86L3VY3NSg'],'train')
        self.assertEqual({k:list(first.values()).count(k) for k in ('train','validation','test')},
                         {'train':5,'validation':2,'test':2})
        with self.assertRaises(ValueError):source_partition(sources|{'extra'})

    def test_constant_observations_have_no_generated_temporal_motion(self):
        values=np.ones((8,576),dtype=np.float32)*.1
        result=descriptor(values,np.ones(8))
        self.assertEqual(result.shape,(2304,))
        np.testing.assert_allclose(result[:576],.1,atol=1e-7)
        np.testing.assert_allclose(result[576:],0,atol=1e-7)

    def test_nonfinite_or_different_frame_support_rejected(self):
        for values,audio in [(np.zeros((7,576)),np.zeros(8)),
                             (np.zeros((8,576)),np.zeros(7)),
                             (np.full((8,576),np.nan),np.ones(8))]:
            with self.assertRaises(ValueError):descriptor(values,audio)

    def test_reference_overlap_keeps_identity_and_background_distinct(self):
        self.assertEqual(iou([1,2,5,6],[1,2,5,6]),1)
        self.assertEqual(iou([1,2,5,6],[7,2,9,6]),0)
        self.assertAlmostEqual(iou([0,0,2,2],[1,0,3,2]),1/3)

    def manifest(self, count, indices):
        return {'samples':[{'reference_iou':.8},{'reference_iou':0}],
            'reference_frames':[{'split':'test','clip':'test_source','frame_index':10,
                                 'sample_indices':indices,'candidate_boxes':[[]]*count}]}

    def test_sole_visible_or_missing_candidate_cannot_qualify(self):
        for count,indices in [(1,[0]),(2,[0]),(0,[])]:
            result=evaluate_frames(self.manifest(count,indices),[.99,.1],'test')
            self.assertEqual(result['annotated_frames'],1)
            self.assertEqual(result['qualified_frames'],0)
            self.assertIsNone(result['frames'][0]['assigned_dog_id'])

    def test_qualified_reference_mismatch_is_counted_without_assignment(self):
        manifest=self.manifest(2,[0,1])
        mismatch=evaluate_frames(manifest,[.1,.9],'test')
        self.assertEqual(mismatch['qualified_frames'],1)
        self.assertEqual(mismatch['qualified_reference_matches'],0)
        self.assertIsNone(mismatch['frames'][0]['assigned_dog_id'])
        match=evaluate_frames(manifest,[.9,.1],'test')
        self.assertEqual(match['qualified_reference_matches'],1)
        tied=evaluate_frames(manifest,[.9,.9],'test')
        self.assertEqual(tied['qualified_frames'],0)


if __name__=='__main__':unittest.main()
