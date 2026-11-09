from dataclasses import replace
from fractions import Fraction
import unittest
import numpy as np
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.visual_identity import Scope
from backend.audio_visual.landmark_motion import LandmarkFrame,measure_landmark_motion


class LandmarkMotionTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(17)
        self.points=rng.uniform(70,180,(46,2))
        self.previous=LandmarkFrame(Scope('recording-a','visual-a'),'track-a',
            VideoFrame(20,40,Fraction(1,100),Fraction(1,25)),self.points,256,256,'a'*64)
        self.current=replace(self.previous,frame=VideoFrame(21,44,Fraction(1,100),Fraction(1,25)),points=self.points.copy())

    def transformed(self,theta=12,scale=1.1,translation=(3,-2)):
        radians=np.radians(theta)
        matrix=scale*np.array([[np.cos(radians),-np.sin(radians)],[np.sin(radians),np.cos(radians)]])
        center=np.array([128.,128.])
        offset=center-matrix@center+translation
        return self.points@matrix.T+offset,matrix,offset

    def test_translation_rotation_scale_cancel_exactly(self):
        points,matrix,offset=self.transformed()
        before=self.points.copy()
        report=measure_landmark_motion(self.previous,replace(self.current,points=points))
        self.assertTrue(report['available'],report)
        self.assertLess(report['region_residual_normalized'],1e-12)
        self.assertLess(report['nonmouth_residual_normalized'],1e-12)
        self.assertAlmostEqual(report['rotation_degrees'],12,places=10)
        self.assertAlmostEqual(report['scale'],1.1,places=10)
        np.testing.assert_allclose(report['fitted_affine_original_2x3'],np.column_stack((matrix,offset)),atol=1e-10)
        np.testing.assert_array_equal(self.points,before)
        self.assertIsNone(report['aperture']);self.assertIsNone(report['assigned_source_id'])
        self.assertFalse(report['visibility_verified']);self.assertFalse(report['automatic_enrollment_enabled'])

    def test_localized_region_change_survives_without_anatomical_claim(self):
        points,_,_=self.transformed()
        points[35:,1]+=12
        report=measure_landmark_motion(self.previous,replace(self.current,points=points))
        self.assertTrue(report['available'],report)
        self.assertLess(report['nonmouth_residual_normalized'],1e-12)
        self.assertAlmostEqual(report['region_residual_normalized'],12/report['normalization_radius_pixels'],places=10)
        self.assertEqual(report['candidate_region_indices'],list(range(35,46)))
        self.assertEqual(report['candidate_region_semantics'],'publisher_coarse_region_unverified_anatomy')
        self.assertEqual(report['mouth_open_status'],'not_inferred')

    def test_normalization_uses_fitted_current_nonmouth_radius(self):
        points,_,_=self.transformed(theta=0,scale=1.2,translation=(0,0))
        report=measure_landmark_motion(self.previous,replace(self.current,points=points))
        self.assertAlmostEqual(report['normalization_radius_pixels'],report['previous_nonmouth_rms_radius_pixels']*1.2)
        self.assertIn('not_robust',report['fit_method'])
        self.assertEqual(report['motion_units'],'rms_landmark_displacement_over_fitted_nonmouth_rms_radius')

    def test_one_point_jitter_is_not_silently_declared_a_robust_fit(self):
        points=self.points.copy();points[0,0]+=15
        report=measure_landmark_motion(self.previous,replace(self.current,points=points))
        self.assertTrue(report['available'],report)
        self.assertGreater(report['nonmouth_residual_normalized'],0)
        self.assertGreater(report['region_residual_normalized'],0)
        self.assertIn('not_robust',report['fit_method'])

    def test_reflections_are_rejected_instead_of_forced_to_rotation(self):
        reflected=self.points.copy();reflected[:,0]=256-reflected[:,0]
        report=measure_landmark_motion(self.previous,replace(self.current,points=reflected))
        self.assertFalse(report['available'])
        self.assertEqual(report['reason'],'reflection_in_nonmouth_fit')
        self.assertIsNone(report['region_residual_normalized'])

    def test_degenerate_missing_and_unavailable_points_remain_unknown(self):
        collapsed=self.points.copy();collapsed[:35]=[100,100]
        line=self.points.copy();line[:35,1]=100
        for changes in ({'points':None},{'points':collapsed},{'points':line},
                        {'quality_available':False},{'occluded':True},{'tiny':True}):
            report=measure_landmark_motion(self.previous,replace(self.current,**changes))
            self.assertFalse(report['available'],report)
            self.assertIsNone(report['nonmouth_residual_normalized'])
            self.assertIsNone(report['region_residual_normalized'])

    def test_model_scope_coordinate_and_clock_errors_rejected(self):
        for changes in ({'model_sha256':'b'*64},{'scope':Scope('other','visual-a')},
                        {'scope':Scope('recording-a','other')},{'tracklet_id':'other'},
                        {'image_width':512},{'frame':self.previous.frame}):
            with self.assertRaises(ValueError):measure_landmark_motion(self.previous,replace(self.current,**changes))

    def test_dropped_frames_and_pts_gaps_are_unavailable(self):
        for frame in (VideoFrame(22,48,Fraction(1,100),Fraction(1,25)),
                      VideoFrame(21,60,Fraction(1,100),Fraction(1,25))):
            report=measure_landmark_motion(self.previous,replace(self.current,frame=frame))
            self.assertFalse(report['available'])
            self.assertIsNone(report['region_residual_normalized'])

    def test_outofbounds_nonfinite_and_invalid_input_shapes_rejected(self):
        bad=self.points.copy();bad[40,0]=256
        nonfinite=self.points.copy();nonfinite[0,0]=float('nan')
        for changes in ({'points':bad},{'points':nonfinite},{'points':self.points[:45]},
                        {'points':self.points[None]},{'model_sha256':'model-name'},
                        {'quality_available':None},{'prediction_provenance':'human_verified'},
                        {'image_width':True}):
            with self.assertRaises(ValueError):measure_landmark_motion(self.previous,replace(self.current,**changes))

    def test_sanity_budgets_abstain_and_configuration_validation_is_explicit(self):
        for transformation,kwargs in (((8,1,(0,0)),{'max_rotation_degrees':3}),
                                     ((0,1.2,(0,0)),{'max_scale_change':.1}),
                                     ((0,1,(15,0)),{'max_center_displacement_radius':.1})):
            points,_,_=self.transformed(*transformation)
            report=measure_landmark_motion(self.previous,replace(self.current,points=points),**kwargs)
            self.assertFalse(report['available'],report)
        for kwargs in ({'max_rotation_degrees':False},{'max_scale_change':float('inf')},
                       {'max_center_displacement_radius':0},{'max_gap_seconds':'0'}):
            with self.assertRaises(ValueError):measure_landmark_motion(self.previous,self.current,**kwargs)


if __name__=='__main__':unittest.main()
