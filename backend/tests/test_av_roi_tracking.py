from dataclasses import replace
from fractions import Fraction
import unittest
import cv2
import numpy as np
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.visual_identity import Scope
from backend.audio_visual.mouth_motion import MouthFrame
from backend.audio_visual.roi_tracking import propagate_mouth_rois


class ROITrackingTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(72)
        self.image=cv2.GaussianBlur(rng.integers(25,210,(140,180),dtype=np.uint8),(3,3),.6)
        self.scope=Scope('recording-a','visual-a')
        self.frame=VideoFrame(5,20,Fraction(1,100),Fraction(1,25))
        self.next_frame=VideoFrame(6,24,Fraction(1,100),Fraction(1,25))
        self.anchor=MouthFrame(self.scope,'track-a',self.frame,self.image,
                               (40,30,140,120),(70,80,110,105),'human_supplied')

    def propagate(self,image=None,frame=None,anchor=None,**kwargs):
        return propagate_mouth_rois(anchor or self.anchor,self.image if image is None else image,
            frame or self.next_frame,scope=self.scope,tracklet_id='track-a',**kwargs)

    def translated(self,x=6,y=3):
        transform=np.array([[1,0,x],[0,1,y]],np.float32)
        return cv2.warpAffine(self.image,transform,(180,140),borderMode=cv2.BORDER_REFLECT),transform

    def test_translation_proposes_original_rois_without_human_or_source_claim(self):
        current,transform=self.translated()
        report=self.propagate(current)
        self.assertTrue(report['available'],report)
        np.testing.assert_allclose(report['affine_original_2x3'],transform,atol=.15)
        np.testing.assert_allclose(report['proposed_head_box'],[46,33,146,123],atol=1)
        np.testing.assert_allclose(report['proposed_mouth_box'],[76,83,116,108],atol=1)
        self.assertFalse(report['human_review']);self.assertFalse(report['visibility_verified'])
        self.assertEqual(report['proposed_roi_provenance'],'model_provisional')
        self.assertIsNone(report['assigned_source_id'])
        self.assertEqual(report['frames_since_localization'],1)

    def test_rotation_and_local_mouth_change_use_nonmouth_similarity_support(self):
        transform=cv2.getRotationMatrix2D((90,75),6,1.03)
        current=cv2.warpAffine(self.image,transform,(180,140),borderMode=cv2.BORDER_REFLECT)
        # Change mouth texture after rotation: this must not become a tracking anchor.
        current[80:103,72:108]=np.clip(current[80:103,72:108].astype(int)+55,0,255).astype(np.uint8)
        report=self.propagate(current)
        self.assertTrue(report['available'],report)
        self.assertAlmostEqual(report['scale'],1.03,delta=.03)
        self.assertAlmostEqual(report['rotation_degrees'],-6,delta=1)
        self.assertGreaterEqual(report['inlier_count'],8)
        expected=np.array([90,75])@transform[:,:2].T+transform[:,2]
        actual=np.array([90,75])@np.array(report['affine_original_2x3'])[:,:2].T+np.array(report['affine_original_2x3'])[:,2]
        np.testing.assert_allclose(actual,expected,atol=.6)

    def test_gaps_occlusion_and_textureless_anchors_stay_unavailable(self):
        variants=[dict(frame=VideoFrame(7,28,Fraction(1,100),Fraction(1,25))),
                  dict(frame=VideoFrame(6,50,Fraction(1,100),Fraction(1,25))),
                  dict(occluded=True),dict(anchor=replace(self.anchor,mouth_visible=False)),
                  dict(anchor=replace(self.anchor,mouth_box=None)),
                  dict(anchor=replace(self.anchor,image=np.zeros_like(self.image)),image=np.zeros_like(self.image))]
        for kwargs in variants:
            report=self.propagate(**kwargs)
            self.assertFalse(report['available'],report)
            self.assertIsNone(report['proposed_mouth_box'])

    def test_scope_track_clock_and_source_bounds_errors(self):
        for scope,track in [(Scope('other','visual-a'),'track-a'),(Scope('recording-a','other'),'track-a'),
                            (self.scope,'other-track')]:
            with self.assertRaises(ValueError):
                propagate_mouth_rois(self.anchor,self.image,self.next_frame,scope=scope,tracklet_id=track)
        with self.assertRaises(ValueError):self.propagate(frame=self.frame)
        with self.assertRaises(ValueError):self.propagate(anchor=replace(self.anchor,mouth_box=(170,80,190,105)))
        with self.assertRaises(ValueError):self.propagate(image=self.image.astype(float))

    def test_transformed_box_outside_image_is_rejected_without_clamping(self):
        anchor=replace(self.anchor,head_box=(40,20,177,120))
        current,_=self.translated(8,2)
        report=self.propagate(current,anchor=anchor)
        self.assertFalse(report['available'],report)
        self.assertEqual(report['reason'],'proposed_region_outside_original_view')
        self.assertIsNone(report['proposed_head_box'])

    def test_rotation_and_scale_budgets_can_abstain(self):
        transform=cv2.getRotationMatrix2D((90,75),8,1.05)
        current=cv2.warpAffine(self.image,transform,(180,140),borderMode=cv2.BORDER_REFLECT)
        report=self.propagate(current,max_rotation_degrees=3)
        self.assertFalse(report['available'],report)
        self.assertIn(report['reason'],('head_rotation_exceeds_budget','head_motion_inconsistent','insufficient_consistent_nonmouth_flow'))
        report=self.propagate(current,max_scale_change=.01)
        self.assertFalse(report['available'],report)

    def test_image_origin_mapping_matches_original_coordinate_transforms(self):
        current,_=self.translated()
        full=self.propagate(current)
        cropped=replace(self.anchor,image=self.image[10:135,10:175],image_origin_xy=(10,10))
        report=self.propagate(current[5:138,5:178],anchor=cropped,image_origin_xy=(5,5))
        self.assertTrue(report['available'],report)
        np.testing.assert_allclose(report['proposed_mouth_box'],full['proposed_mouth_box'],atol=1)
        self.assertAlmostEqual(report['head_center_displacement_pixels'],full['head_center_displacement_pixels'],delta=.3)

    def test_step_budget_requires_fresh_localization_and_never_inherits_human_role(self):
        report=self.propagate(frames_since_localization=5,max_propagation_steps=5)
        self.assertFalse(report['available'])
        self.assertEqual(report['reason'],'fresh_localization_required')
        report=self.propagate(anchor=replace(self.anchor,roi_provenance='model_provisional'),frames_since_localization=4)
        self.assertTrue(report['available'],report)
        self.assertEqual(report['frames_since_localization'],5)
        self.assertFalse(report['human_review'])

    def test_no_shared_original_view_and_translation_budget_abstain(self):
        current,_=self.translated()
        report=self.propagate(current,max_translation_pixels=2)
        self.assertFalse(report['available'])
        cropped=current[40:130,45:150]
        report=self.propagate(cropped,image_origin_xy=(45,40))
        self.assertFalse(report['available'])
        self.assertEqual(report['reason'],'anchor_head_outside_shared_original_view')

    def test_numeric_and_configuration_budgets_are_explicit(self):
        for kwargs in ({'max_translation_pixels':True},{'max_rotation_degrees':float('nan')},
                       {'max_scale_change':False},{'max_gap_seconds':'0'},
                       {'frames_since_localization':-1},{'max_propagation_steps':31}):
            with self.assertRaises(ValueError):self.propagate(**kwargs)


if __name__=='__main__':unittest.main()
