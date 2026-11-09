from dataclasses import replace
from fractions import Fraction
import unittest
import cv2
import numpy as np

from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.visual_identity import Scope
from backend.audio_visual.mouth_motion import MouthFrame, measure_mouth_motion


class MouthMotionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.image = rng.integers(35, 200, (96, 128), dtype=np.uint8)
        self.image = cv2.GaussianBlur(self.image, (3, 3), .6)
        self.scope = Scope('recording-a', 'visual-run-a')
        self.previous = MouthFrame(self.scope, 'tracklet-a',
            VideoFrame(10, 100, Fraction(1, 100), Fraction(1, 25)),
            self.image, (0, 0, 128, 96), (45, 45, 75, 65), 'human_supplied')
        self.current = replace(self.previous,
            frame=VideoFrame(11, 104, Fraction(1, 100), Fraction(1, 25)), image=self.image.copy())

    def shifted(self, mouth_change=False):
        transform = np.array([[1, 0, 3], [0, 1, 2]], np.float32)
        shifted = cv2.warpAffine(self.image, transform, (128, 96), borderMode=cv2.BORDER_REFLECT)
        if mouth_change:
            shifted[47:67, 48:78] = np.clip(shifted[47:67, 48:78].astype(int)+65, 0, 255).astype(np.uint8)
        return replace(self.current, image=shifted, mouth_box=(48, 47, 78, 67))

    def test_head_translation_is_removed_but_not_called_mouth_open(self):
        before = self.image.copy()
        report = measure_mouth_motion(self.previous, self.shifted())
        self.assertTrue(report['available'], report)
        self.assertAlmostEqual(report['residual_head_translation_xy'][0], 3, delta=.15)
        self.assertAlmostEqual(report['residual_head_translation_xy'][1], 2, delta=.15)
        self.assertGreater(report['local_motion'], .02)
        self.assertLess(report['compensated_motion'], report['local_motion']*.2)
        self.assertEqual(report['mouth_open_status'], 'not_inferred')
        self.assertIsNone(report['assigned_source_id'])
        self.assertFalse(report['automatic_enrollment_enabled'])
        np.testing.assert_array_equal(self.image, before)

    def test_local_change_survives_head_translation_compensation(self):
        report = measure_mouth_motion(self.previous, self.shifted(mouth_change=True))
        control = measure_mouth_motion(self.previous, self.shifted())
        self.assertTrue(report['available'], report)
        self.assertGreater(report['compensated_motion'], .2)
        self.assertGreater(report['compensated_motion'], control['compensated_motion']+.15)
        self.assertLess(report['compensated_global_motion'], .02)
        self.assertGreaterEqual(report['compensated_motion'], 0)

    def test_still_texture_reports_real_zero_motion(self):
        report = measure_mouth_motion(self.previous, self.current)
        self.assertTrue(report['available'], report)
        self.assertEqual(report['local_motion'], 0)
        self.assertEqual(report['compensated_motion'], 0)
        self.assertEqual(report['motion_units'], 'mean_absolute_grayscale_difference_0_1')

    def test_dropped_frame_gap_occlusion_and_missing_regions_are_unavailable(self):
        variants = [replace(self.current, frame=VideoFrame(12, 108, Fraction(1, 100), Fraction(1,25))),
                    replace(self.current, frame=VideoFrame(11, 130, Fraction(1, 100), Fraction(1,25))),
                    replace(self.current, mouth_visible=False), replace(self.current, occluded=True),
                    replace(self.current, mouth_box=None), replace(self.current, head_box=None),
                    replace(self.current, mouth_box=(45, 45, 48, 48)),
                    replace(self.current, head_box=(1, 0, 128, 96))]
        for current in variants:
            with self.subTest(current=current.frame, mouth=current.mouth_box):
                report = measure_mouth_motion(self.previous, current)
                self.assertFalse(report['available'])
                self.assertIsNone(report['local_motion'])
                self.assertIsNone(report['compensated_motion'])

    def test_scope_track_and_clock_errors_are_rejected(self):
        variants = [replace(self.current, scope=Scope('other', 'visual-run-a')),
                    replace(self.current, scope=Scope('recording-a', 'other-run')),
                    replace(self.current, tracklet_id='other-track'),
                    replace(self.current, frame=self.previous.frame),
                    replace(self.current, frame=VideoFrame(11, 99, Fraction(1,100), Fraction(1,25)))]
        for current in variants:
            with self.assertRaises(ValueError): measure_mouth_motion(self.previous, current)

    def test_bounds_numeric_provenance_and_visibility_errors(self):
        variants = [replace(self.current, mouth_box=(0, 0, 200, 20)),
                    replace(self.current, mouth_box=(45, 45, 44, 60)),
                    replace(self.current, mouth_box=(45.5, 45, 75, 65)),
                    replace(self.current, head_box=(10, 10, 70, 70)),
                    replace(self.current, roi_provenance='inferred_from_dog_box'),
                    replace(self.current, mouth_visible=None),
                    replace(self.current, image=self.image.astype(float)),
                    replace(self.current, image=np.full(self.image.shape, float('nan'))),
                    replace(self.current, image_origin_xy=(-1,0)),
                    replace(self.current, image=np.zeros((96,128,4),np.uint8))]
        for current in variants:
            with self.assertRaises(ValueError): measure_mouth_motion(self.previous, current)

    def test_explicit_original_origin_preserves_crop_coordinates(self):
        first = replace(self.previous, head_box=(20,20,110,90))
        second = replace(self.current, head_box=(20,20,110,90))
        full = measure_mouth_motion(first, second)
        cropped_first = replace(first, image=self.image[10:95,10:120], image_origin_xy=(10,10))
        cropped_second = replace(second, image=self.image[15:95,15:120], image_origin_xy=(15,15))
        cropped = measure_mouth_motion(cropped_first, cropped_second)
        self.assertTrue(full['available'], full)
        self.assertEqual(full, cropped)

    def test_head_box_origin_shift_is_retained_separately(self):
        shifted = self.shifted()
        first = replace(self.previous, head_box=(10,10,110,80))
        second = replace(shifted, head_box=(13,12,113,82))
        report = measure_mouth_motion(first, second)
        self.assertTrue(report['available'], report)
        self.assertEqual(report['head_box_translation_xy'], [3,2])
        self.assertAlmostEqual(report['original_head_translation_xy'][0],3,delta=.1)
        self.assertAlmostEqual(report['original_head_translation_xy'][1],2,delta=.1)
        self.assertLess(report['compensated_motion'],.001)

    def test_textureless_head_remains_unavailable_even_if_mouth_changes(self):
        first = np.zeros_like(self.image); second = first.copy(); second[45:65,45:75]=255
        report = measure_mouth_motion(replace(self.previous,image=first), replace(self.current,image=second))
        self.assertFalse(report['available'])
        self.assertEqual(report['reason'],'insufficient_nonmouth_texture')
        self.assertIsNone(report['compensated_motion'])

    def test_bgr_inputs_and_global_exposure_change_remain_measurements(self):
        bgr = np.repeat(self.image[:, :, None], 3, axis=2)
        changed = np.clip(bgr.astype(int)+30, 0, 255).astype(np.uint8)
        report = measure_mouth_motion(replace(self.previous,image=bgr),
                                      replace(self.current,image=changed,roi_provenance='model_provisional'))
        self.assertTrue(report['available'], report)
        self.assertGreater(report['compensated_global_motion'], .08)
        self.assertGreater(report['compensated_motion'], .08)
        self.assertIsNone(report['assigned_source_id'])
        self.assertEqual(report['roi_provenance'], ['human_supplied','model_provisional'])

    def test_configuration_is_bounded_and_boolean_is_not_numeric(self):
        for kwargs in ({'minimum_mouth_pixels':True},{'max_translation_pixels':100},
                       {'max_gap_seconds':'0'},{'max_gap_seconds':'inf'}):
            with self.assertRaises(ValueError): measure_mouth_motion(self.previous,self.current,**kwargs)


if __name__ == '__main__': unittest.main()
