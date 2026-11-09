import unittest
from dataclasses import replace
from fractions import Fraction
import numpy as np
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.visual_identity import Scope
from backend.audio_visual.landmark_motion import LandmarkFrame
from backend.audio_visual.lip_geometry import predicted_lip_separation,LANDMARK_MODEL_SHA256


class PredictedLipGeometryTests(unittest.TestCase):
    def observation(self):
        points=np.random.default_rng(1).uniform(60,140,(46,2));points[38]=[90,100];points[41]=[90,108]
        return LandmarkFrame(Scope('recording','run'),'track',VideoFrame(17,17017,Fraction(1,30000),Fraction(1001,30000)),points,512,512,LANDMARK_MODEL_SHA256)
    def test_pinned_pair_and_no_behavior_or_visibility_claim(self):
        result=predicted_lip_separation(self.observation());self.assertEqual(result['predicted_lip_separation_pixels'],8)
        self.assertEqual(result['original_frame_index'],17);self.assertEqual(result['pts'],17017)
        self.assertEqual((result['upper_lip_midpoint_index'],result['lower_lip_midpoint_index']),(38,41))
        self.assertFalse(result['visibility_verified']);self.assertIsNone(result['physical_aperture']);self.assertIsNone(result['assigned_source_id']);self.assertEqual(result['mouth_open_status'],'not_inferred')
    def test_translation_rotation_and_scale_invariance(self):
        obs=self.observation();base=predicted_lip_separation(obs);theta=.4;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        transformed=replace(obs,points=obs.points@r.T*1.3+[100,20])
        result=predicted_lip_separation(transformed)
        self.assertAlmostEqual(base['predicted_lip_separation_normalized'],result['predicted_lip_separation_normalized'])
        self.assertAlmostEqual(result['predicted_lip_separation_pixels'],8*1.3)
    def test_whisker_nose_chin_tongue_not_lip_pair(self):
        obs=self.observation();before=predicted_lip_separation(obs);points=obs.points.copy();points[[35,36,37,42,45]]+=10
        self.assertEqual(before['predicted_lip_separation_normalized'],predicted_lip_separation(replace(obs,points=points))['predicted_lip_separation_normalized'])
    def test_missing_quality_occlusion_and_tiny_are_unavailable_not_zero(self):
        for changes in [dict(points=None),dict(quality_available=False),dict(occluded=True),dict(tiny=True)]:
            result=predicted_lip_separation(replace(self.observation(),**changes));self.assertFalse(result['available']);self.assertIsNone(result['predicted_lip_separation_normalized'])
    def test_unreviewed_model_rejected(self):
        with self.assertRaises(ValueError):predicted_lip_separation(replace(self.observation(),model_sha256='a'*64))
    def test_degenerate_normalization_is_unavailable(self):
        obs=self.observation();points=obs.points.copy();points[:35]=[100,100]
        result=predicted_lip_separation(replace(obs,points=points));self.assertFalse(result['available']);self.assertIsNone(result['predicted_lip_separation_normalized'])
    def test_zero_predicted_distance_is_numeric_not_inferred_closed_mouth(self):
        obs=self.observation();points=obs.points.copy();points[41]=points[38];result=predicted_lip_separation(replace(obs,points=points))
        self.assertTrue(result['available']);self.assertEqual(result['predicted_lip_separation_normalized'],0);self.assertEqual(result['mouth_open_status'],'not_inferred')


class AdjacentPredictedLipChangeTests(unittest.TestCase):
    def pair(self):
        fixture=PredictedLipGeometryTests();obs=fixture.observation();a=predicted_lip_separation(obs)
        points=obs.points.copy();points[41]+=[0,4]
        b=predicted_lip_separation(replace(obs,points=points,frame=VideoFrame(18,18018,Fraction(1,30000),Fraction(1001,30000))))
        return a,b
    def test_change_units_and_sign_separate_from_distance(self):
        from scripts.analyze_dog_lip_geometry import adjacent_changes
        a,b=self.pair();r=adjacent_changes(a,b);self.assertTrue(r['available']);self.assertGreater(r['signed_normalized_separation_change'],0)
        self.assertEqual(r['absolute_normalized_separation_change'],abs(b['predicted_lip_separation_normalized']-a['predicted_lip_separation_normalized']))
        self.assertNotEqual(r['units'],a['units']);self.assertIsNone(r['assigned_source_id'])
    def test_gap_is_not_interpolated(self):
        from scripts.analyze_dog_lip_geometry import adjacent_changes
        a,b=self.pair();b['original_frame_index']+=1;r=adjacent_changes(a,b);self.assertFalse(r['available']);self.assertIsNone(r['signed_normalized_separation_change'])
    def test_missing_observation_does_not_become_zero(self):
        from scripts.analyze_dog_lip_geometry import adjacent_changes
        a,b=self.pair();b.update(available=False,predicted_lip_separation_normalized=None);r=adjacent_changes(a,b);self.assertFalse(r['available']);self.assertIsNone(r['absolute_normalized_separation_change'])
    def test_identity_and_clock_mismatch_rejected(self):
        from scripts.analyze_dog_lip_geometry import adjacent_changes
        for k,v in [('tracklet_id','another'),('pts',1)]:
            a,b=self.pair();b[k]=v
            with self.assertRaises(ValueError):adjacent_changes(a,b)


class LipPredictionBindingTests(unittest.TestCase):
    def inputs(self):
        source=dict(crop_id='crop',recording_id='recording',tracklet_id='track',original_frame_index=1,pts=1001,time_base='1/30000',sha256='a'*64)
        return dict(source),dict(source),{k:source[k] for k in ['crop_id','tracklet_id','original_frame_index']}
    def test_matching_manifest_and_prediction_cannot_rebind_recording(self):
        from scripts.analyze_dog_lip_geometry import validate_prediction_identity
        prediction,source,obs=self.inputs();prediction['recording_id']=source['recording_id']='other'
        with self.assertRaisesRegex(ValueError,'recording'):validate_prediction_identity(prediction,source,obs,'recording')
    def test_matching_manifest_and_prediction_cannot_rebind_original_frame(self):
        from scripts.analyze_dog_lip_geometry import validate_prediction_identity
        prediction,source,obs=self.inputs();prediction['original_frame_index']=source['original_frame_index']=2
        with self.assertRaisesRegex(ValueError,'preparation'):validate_prediction_identity(prediction,source,obs,'recording')
    def test_matching_manifest_and_prediction_cannot_rebind_track(self):
        from scripts.analyze_dog_lip_geometry import validate_prediction_identity
        prediction,source,obs=self.inputs();prediction['tracklet_id']=source['tracklet_id']='other'
        with self.assertRaisesRegex(ValueError,'preparation'):validate_prediction_identity(prediction,source,obs,'recording')
