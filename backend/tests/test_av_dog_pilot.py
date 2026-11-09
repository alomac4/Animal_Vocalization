"""Synthetic integration invariants; no animal/source accuracy ground truth."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.analyze_dog_vocalizer_pilot import analyze,read_original_frame
from scripts.prepare_dog_roi_sampling import select_crops
from scripts.run_dog_pilot_experiment import interpreter_path,publish_empty_face_batch
from scripts.compare_dog_roi_sampling import compare
from scripts.prepare_dog_vocalizer_pilot import make_visual_run_id


class DogPilotIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);(self.root/'frames').mkdir()
        pixels=np.random.default_rng(0).integers(0,255,(64,64,3),dtype=np.uint8)
        frames=[]; crops=[]; observations=[]; predictions=[]
        for index in range(2):
            path=self.root/'frames'/f'{index}.npy';np.save(path,pixels,allow_pickle=False)
            frames.append({'original_frame_index':index,'pts':index,'time_base':'1/30','duration':'1/30',
                'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            crop={'crop_id':f'c{index}','recording_id':'r','tracklet_id':'t','original_frame_index':index,
                  'pts':index,'time_base':'1/30','sha256':'d'*64,'path':'unused_numeric_crop.npy'}
            crops.append(crop);observations.append({'crop_id':f'c{index}','tracklet_id':'t',
                'original_frame_index':index,'box_xyxy':[0,0,64,64]})
            predictions.append({**crop,'status':'predicted_requires_review','mouth_region_candidate_xyxy':[20,35,45,50],
                'face_box_xyxy':[0,0,64,64]})
        manifest={'schema_version':'1.0','crops':crops};self.manifest=self.root/'face_batch_00.json';self.write(self.manifest,manifest)
        self.face={'manifest_sha256':hashlib.sha256(self.manifest.read_bytes()).hexdigest(),'crops':predictions,
            'worker_startup_and_allocation_seconds':0,'model_runtime':{},'total_wall_seconds':0}
        self.prep={'assigned_source_tracklet_id':None,'trusted_enrollment_enabled':False,'recording_id':'r','run_id':'run',
            'source_sha256':'a'*64,'frames':frames,'observations':observations,'face_batch_manifests':[str(self.manifest)],
            'analyzed_audio_stream_index':1,'wall_seconds':{'preparation_total':0},
            'audio':{'sample_rate':1000,'decoded_excerpt_sample_frames':100,'stream_start_seconds':'0',
                'envelope_kind':'synthetic','envelope':[{'start_sample':i,'end_sample':i+20,'rms':.2} for i in range(0,100,20)]}}
        self.save()

    def write(self,path,data):path.write_text(json.dumps(data))
    def save(self):
        self.write(self.root/'preparation.json',self.prep)
        self.write(self.root/'face_predictions_00.json',self.face)

    def test_real_motion_path_never_promotes_prediction_to_source_label(self):
        r=analyze(self.root)
        self.assertEqual(r['original_frame_count'],2)
        self.assertEqual(r['available_motion_pairs'],1)
        self.assertEqual(r['available_whole_dog_motion_pairs'],1)
        self.assertEqual(len(r['synchrony_by_tracklet'][0]['conditions']),3)
        self.assertEqual(r['attribution_status'],'abstained')
        self.assertIsNone(r['attribution_accuracy'])
        self.assertIsNone(r['assigned_source_tracklet_id'])
        self.assertFalse(r['trusted_enrollment_enabled'])
        self.assertFalse(r['motion_pairs'][0]['usable_as_trusted_attribution_evidence'])
        self.assertTrue(r['synchrony_by_tracklet'][0]['conditions'][0]['primary_unverified_alignment']['missing']['local'])

    def test_new_track_off_grid_is_localized_without_selecting_audio_scores(self):
        crops=[{'crop_id':f'{frame}_{track}','tracklet_id':track,'original_frame_index':frame}
               for frame,track in [(0,'a'),(1,'a'),(1,'b'),(2,'a'),(2,'b'),(6,'a'),(6,'b')]]
        selected=select_crops(crops,0,6)
        self.assertEqual([row['crop_id'] for row in selected],['0_a','1_b','6_a','6_b'])

    def test_isolated_python_symlink_path_keeps_venv_identity(self):
        import sys
        linked=self.root/'isolated-python';linked.symlink_to(Path(sys.executable).resolve())
        self.assertEqual(interpreter_path(linked),str(linked.absolute()))
        self.assertNotEqual(interpreter_path(linked),str(linked.resolve()))

    def test_sparse_only_empty_dogs_abstains_without_dense_files_or_model_inference(self):
        self.prep['observations']=[];self.prep['face_batch_manifests']=[];self.prep['original_first_frame_index']=0;self.save()
        sparse=self.root/'sparse-v1';sparse.mkdir()
        self.write(sparse/'selection.json',{'stride':6,'selected_crops':0})
        manifest=sparse/'face_batch_00.json'
        self.write(manifest,{'schema_version':'1.0','purpose':'noncommercial_research',
            'source_sha256':'a'*64,'crops':[]})
        publish_empty_face_batch(manifest,sparse/'face_predictions_00.json')
        report=compare(self.root,dense_comparator=False)
        self.assertEqual(report['dense_model_crops'],0)
        self.assertEqual(report['sparse_model_crops'],0)
        self.assertFalse(report['dense_prediction_comparison']['executed'])
        self.assertIsNone(report['localization_stage_speedup_in_this_run'])
        self.assertIsNone(report['assigned_source_tracklet_id'])
        self.assertFalse(report['trusted_enrollment_enabled'])
        self.assertEqual(report['attribution_status'],'abstained')
        self.assertFalse((self.root/'analysis-v3.json').exists())

    def test_sparse_only_nonempty_path_needs_no_dense_predictions(self):
        self.prep['original_first_frame_index']=0;self.save()
        sparse=self.root/'sparse-v1';sparse.mkdir()
        self.write(sparse/'selection.json',{'stride':6,'selected_crops':1})
        crop=self.face['crops'][0]
        fields=['crop_id','recording_id','tracklet_id','original_frame_index','pts','time_base','sha256','path']
        manifest={'schema_version':'1.0','purpose':'noncommercial_research','source_sha256':'a'*64,
                  'crops':[{key:crop[key] for key in fields}]}
        self.write(sparse/'face_batch_00.json',manifest)
        result=dict(self.face,crops=[crop],source_sha256='a'*64,
                    manifest_sha256=hashlib.sha256((sparse/'face_batch_00.json').read_bytes()).hexdigest())
        self.write(sparse/'face_predictions_00.json',result)
        report=compare(self.root,dense_comparator=False)
        self.assertEqual(report['dense_model_crops'],0)
        self.assertEqual(report['sparse_model_crops'],1)
        self.assertEqual(report['observed_dog_crops'],2)
        self.assertIsNone(report['dense_analysis_sha256'])
        self.assertFalse((self.root/'face-v2').exists())
        self.assertEqual(report['attribution_status'],'abstained')

    def test_tracker_scope_changes_with_source_window_or_configuration(self):
        config={'detector_imgsz':640,'tracker':'ocsort'}
        original=make_visual_run_id('a'*64,0,48,config)
        self.assertEqual(original,make_visual_run_id('a'*64,0,48,dict(reversed(list(config.items())))))
        for other in [make_visual_run_id('b'*64,0,48,config),make_visual_run_id('a'*64,48,96,config),
                      make_visual_run_id('a'*64,0,48,dict(config,detector_imgsz=320))]:
            self.assertNotEqual(original,other)
        with self.assertRaises(ValueError):make_visual_run_id('a'*64,48,48,config)

    def test_original_pixel_tampering_rejected(self):
        path=Path(self.prep['frames'][0]['path']);path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'provenance'):analyze(self.root)

    def test_oversized_numeric_header_rejected_before_allocation(self):
        path=self.root/'frames'/'huge.npy'
        with path.open('wb') as handle:
            np.lib.format.write_array_header_1_0(handle,{'shape':(10**9,10**9,3),'fortran_order':False,'descr':'|u1'})
        with self.assertRaises(ValueError):read_original_frame(path,hashlib.sha256(path.read_bytes()).hexdigest())

    def test_face_output_clock_swap_rejected(self):
        self.face['crops'][0]['pts']=15;self.save()
        with self.assertRaisesRegex(ValueError,'clock'):analyze(self.root)

    def test_lost_face_observation_and_cross_track_swap_rejected(self):
        original=list(self.face['crops']);self.face['crops']=original[:1];self.save()
        with self.assertRaises(ValueError):analyze(self.root)
        self.face['crops']=original;self.face['crops'][1]['tracklet_id']='other';self.save()
        with self.assertRaises(ValueError):analyze(self.root)


if __name__=='__main__':unittest.main()
