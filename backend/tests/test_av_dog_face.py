import hashlib
import sys
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest
import numpy as np
from backend.audio_visual.dog_face import (letterbox,face_geometry,landmark_input,
                                          project_landmarks,read_crop,run_batch,validate_rgb)


class DogFaceGeometryTests(unittest.TestCase):
    def test_rounded_letterbox_uses_distinct_actual_axis_scales(self):
        rgb=np.zeros((123,301,3),dtype=np.uint8)
        x,g=letterbox(rgb)
        self.assertEqual(x.shape,(1,224,224,3))
        self.assertEqual(g['resize_wh'],[224,92])
        self.assertEqual(g['padding_xy'],[0,66])
        self.assertNotEqual(g['scale_xy'][0],g['scale_xy'][1])
        face=face_geometry([[0,66/224,1,158/224]],g)
        np.testing.assert_allclose(face['face_box_xyxy'],[0,0,301,123])
        self.assertEqual(face['landmark_crop_xyxy'],[0,0,301,123])

    def test_outward_integer_crop_and_coordinate_projection(self):
        _,g=letterbox(np.zeros((224,224,3),dtype=np.uint8))
        face=face_geometry([[.25,.25,.75,.75]],g)
        self.assertEqual(face['landmark_crop_xyxy'],[44,44,180,180])
        points=np.full((1,92),.5)
        points.reshape(46,2)[35]=[.25,.25]
        points.reshape(46,2)[45]=[.75,.75]
        result=project_landmarks(points,face['landmark_crop_xyxy'])
        np.testing.assert_allclose(result['landmarks_dog_crop_xy'][0],[112,112])
        self.assertEqual(result['mouth_region_candidate_xyxy'],[78,78,146,146])
        self.assertIsNone(result['mouth_aperture'])
        self.assertIsNone(result['per_point_visibility'])
        self.assertIsNone(result['source_assignment'])
        self.assertTrue(result['mouth_region_requires_manual_review'])

    def test_published_endpoint_sorting_is_explicit_not_a_face_rejection(self):
        _,g=letterbox(np.zeros((224,224,3),dtype=np.uint8))
        raw=[[.75,.75,.25,.25]]
        result=face_geometry(raw,g)
        np.testing.assert_allclose(result['face_box_xyxy'],[56,56,168,168])
        self.assertEqual(result['face_box_raw_normalized_xyxy'],raw[0])
        self.assertEqual(result['face_box_canonical_normalized_xyxy'],[.25,.25,.75,.75])
        self.assertEqual(result['face_box_axes_reordered'],{'x':True,'y':True})
        ordered=face_geometry([[.25,.25,.75,.75]],g)
        self.assertEqual(ordered['face_box_axes_reordered'],{'x':False,'y':False})
        self.assertEqual(result['landmark_crop_xyxy'],ordered['landmark_crop_xyxy'])

    def test_preserves_outside_predictions_without_clamping_or_valid_roi(self):
        points=np.full((1,92),.5);points.reshape(46,2)[35]=[-.1,1.1]
        result=project_landmarks(points,[10,20,110,120])
        np.testing.assert_allclose(result['landmarks_dog_crop_xy'][35],[0,130])
        self.assertEqual(result['outside_normalized_crop_count'],1)
        self.assertIsNone(result['mouth_region_candidate_xyxy'])

    def test_invalid_prediction_and_padding_only_face_are_unavailable(self):
        _,g=letterbox(np.zeros((20,300,3),dtype=np.uint8))
        for box in ([[.8,.8,.8,.8]],[[0,0,1,.1]],[[0,0,1,2]],[[0,0,float('nan'),1]]):
            with self.assertRaises(ValueError):face_geometry(box,g)
        with self.assertRaises(ValueError):project_landmarks(np.zeros((46,2)),[0,0,10,10])
        with self.assertRaises(ValueError):project_landmarks(np.full((1,92),float('nan')),[0,0,10,10])

    def test_numeric_rgb_contract_and_preprocessing_range(self):
        rgb=np.full((40,60,3),255,dtype=np.uint8)
        data=landmark_input(rgb,[0,0,60,40])
        self.assertEqual(data.dtype,np.float32)
        self.assertEqual(data.shape,(1,384,384,3))
        self.assertTrue((data==1).all())
        for invalid in (rgb.astype(np.float32),rgb[:,:,0],np.zeros((3,40,3),np.uint8),np.zeros((1025,4,3),np.uint8)):
            with self.assertRaises(ValueError):validate_rgb(invalid)
        with self.assertRaises(ValueError):landmark_input(rgb,[0,0,61,40])


class DogFaceInputTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'crop.npy'

    def save(self,array):
        np.save(self.path,array,allow_pickle=False)
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_load_is_content_bound_and_rejects_object_array_before_pickle(self):
        rgb=np.zeros((24,32,3),np.uint8);digest=self.save(rgb)
        loaded,size=read_crop(self.path,digest)
        np.testing.assert_array_equal(loaded,rgb);self.assertGreater(size,rgb.nbytes)
        with self.assertRaises(ValueError):read_crop(self.path,'a'*64)
        np.save(self.path,np.array([object()],dtype=object),allow_pickle=True)
        with self.assertRaises(ValueError):read_crop(self.path,hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_huge_shape_header_rejected_before_allocation(self):
        with self.path.open('wb') as handle:
            np.lib.format.write_array_header_1_0(handle,{'shape':(10**9,10**9,3),'fortran_order':False,'descr':'|u1'})
        with self.assertRaises(ValueError):read_crop(self.path,hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_manifest_scope_ids_clocks_budgets_and_hash_pins(self):
        digest=self.save(np.zeros((24,32,3),np.uint8))
        row={'crop_id':'c','recording_id':'r','tracklet_id':'t','original_frame_index':0,
             'pts':15,'time_base':'1/30','path':str(self.path),'sha256':digest}
        base={'schema_version':'1.0','purpose':'noncommercial_research','crops':[row]}
        # Bad models rejected before any Python/TF process can start.
        with self.assertRaisesRegex(ValueError,'Pinned model'):run_batch(base,self.temp.name,'missing-python')
        for changed in ({'crops':[row]*129},{'purpose':'production'},{'crops':[row,row]},
                        {'source_sha256':'invalid'}, {'crops':[dict(row,original_frame_index=True)]},
                        {'crops':[dict(row,time_base=1/30)]},{'crops':[dict(row,profile_id='assigned')]}):
            with self.assertRaises(ValueError):run_batch(dict(base,**changed),self.temp.name,'missing-python')
        with self.assertRaises(ValueError):run_batch(base,self.temp.name,'missing-python',timeout_seconds=True)

    def test_worker_deadline_kills_child_and_removes_private_inputs(self):
        import backend.audio_visual.dog_face as module
        digest=self.save(np.zeros((24,32,3),np.uint8))
        row={'crop_id':'c','recording_id':'r','tracklet_id':'t','original_frame_index':0,
             'pts':15,'time_base':'1/30','path':str(self.path),'sha256':digest}
        models={}
        for name in ('face.fixture','landmarks.fixture'):
            path=Path(self.temp.name)/name;path.write_bytes(b'fixture-not-a-model')
            models[name]=(path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
        worker="""import json,sys,time
print(json.dumps({'ready':True,'tensorflow_version':'fixture-no-TF','allocation_seconds':{}}),flush=True)
sys.stdin.readline()
time.sleep(30)
"""
        processes=[]; private_directories=[]; original=module.subprocess.Popen
        original_temporary=module.tempfile.TemporaryDirectory
        def capture(*args,**kwargs):
            child=original(*args,**kwargs);processes.append(child);return child
        def capture_temporary(*args,**kwargs):
            directory=original_temporary(*args,**kwargs);private_directories.append(Path(directory.name));return directory
        with patch.object(module,'MODELS',models),patch.object(module,'WORKER',worker),patch.object(module.subprocess,'Popen',capture),patch.object(module.tempfile,'TemporaryDirectory',capture_temporary):
            with self.assertRaises(TimeoutError):
                run_batch({'schema_version':'1.0','purpose':'noncommercial_research','crops':[row]},
                          self.temp.name,sys.executable,timeout_seconds=1)
        self.assertEqual(len(processes),1)
        self.assertIsNotNone(processes[0].poll())
        self.assertTrue(processes[0].stdin.closed)
        self.assertTrue(processes[0].stdout.closed)
        self.assertTrue(private_directories)
        self.assertTrue(all(not path.exists() for path in private_directories))


if __name__=='__main__':unittest.main()
