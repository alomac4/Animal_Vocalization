"""Offline detector resolution is explicit, bounded and track-scope affecting."""
import argparse
import contextlib
import io
import unittest
from scripts.prepare_dog_vocalizer_pilot import add_detector_resolution_argument,detector_resolution,make_visual_run_id
from scripts.run_dog_pilot_experiment import add_detector_resolution_argument as driver_option


class DetectorResolutionTests(unittest.TestCase):
    def test_both_entrypoints_keep_existing_default_and_accept960(self):
        for add_option in [add_detector_resolution_argument,driver_option]:
            parser=argparse.ArgumentParser();add_option(parser)
            self.assertEqual(parser.parse_args([]).detector_imgsz,640)
            self.assertEqual(parser.parse_args(['--detector-imgsz','960']).detector_imgsz,960)
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):parser.parse_args(['--detector-imgsz','4096'])
    def test_programmatic_validation_rejects_unbounded_or_noninteger_size(self):
        for value in [None,True,640.0,'960',320,4096]:
            with self.assertRaises(ValueError):detector_resolution(value)
        for value in [640,960,1280]:self.assertEqual(detector_resolution(value),value)
    def test_resolution_change_isolated_in_track_scope(self):
        common={'detector_confidence':.25,'tracker':'ocsort','detector_sha256':'d'*64}
        a=make_visual_run_id('a'*64,248,296,dict(common,detector_imgsz=640))
        b=make_visual_run_id('a'*64,248,296,dict(common,detector_imgsz=960))
        self.assertNotEqual(a,b)
        self.assertEqual(b,make_visual_run_id('a'*64,248,296,dict(common,detector_imgsz=960)))
