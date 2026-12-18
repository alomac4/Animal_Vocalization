"""Synthetic policy/namespace fixtures, never animal attribution accuracy tests."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from backend.audio_visual.bark_matching import acoustic_depth_options, match_events, empty, gates
from backend.audio_visual.breed_compatibility import BreedSemanticTable
from backend.audio_visual.bark_visual import read_observations, write_observations
from backend.audio_visual.bark_attribution import (acoustic_level,mouth_evidence,mouth_sampling_options,
    select_mouth_frames,validate_matches,visual_depth_evidence)


class ProposalPhaseTests(unittest.TestCase):
    def test_proposal_phase_never_attempts_matching(self):
        from unittest.mock import patch
        from backend.audio_visual.application import analyze_upload
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'config.json'
            config.write_text(json.dumps({'model': 'panns', 'model_rate': 32000, 'window_seconds': 1.0,
                                          'hop_seconds': .5, 'bark_matching': {'enabled': True}}))
            source = Path(tmp) / 'input.video'
            with patch('backend.audio_visual.pipeline.analyze_source', return_value=({'fixture': True}, [], [])), \
                    patch('backend.audio_visual.bark_results.bark_analysis', return_value={'status': 'ready'}), \
                    patch('backend.audio_visual.bark_attribution.analyze_matches', return_value={'status': 'ready'}) as matches:
                metadata, _, _ = analyze_upload(source, config, None, matching=False)
                matches.assert_not_called()
                self.assertNotIn('bark_matching', metadata)
                metadata, _, _ = analyze_upload(source, config, None)
                matches.assert_called_once()
                self.assertEqual(metadata['bark_matching'], {'status': 'ready'})
            with self.assertRaises(ValueError):
                analyze_upload(source, config, None, matching='no')


def table():
    return BreedSemanticTable.from_dict(dict(version='fixture',provenance='Synthetic arithmetic only',
        evidence_kind='synthetic_fixture',labels=['husky','alaskan malamute','chihuahua'],
        similarities=[dict(left='husky',right='alaskan malamute',similarity=.65),
                      dict(left='husky',right='chihuahua',similarity=0)]))


def event(index, mouth=False, vector=(1.,0.), breed='husky'):
    return dict(start_seconds=index*3.,end_seconds=index*3.+.5,
        context_start_original_sample=index*48000,context_end_original_sample=index*48000+32000,
        embedding=vector,breed_weights={'husky':1.},content_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
        candidates={1:dict(breed=breed,visible_frames=10,mouth=dict(available=mouth,
            score=.9 if mouth else 0.,control=.1,coverage=1.,pair_count=20 if mouth else 0))})


class MatchingTests(unittest.TestCase):
    def test_single_visible_or_breed_match_does_not_seed_signature(self):
        results=match_events([event(i) for i in range(3)],table())
        self.assertTrue(all(x['suggested_dog_id'] is None for x in results))

    def test_two_independent_mouth_anchors_allow_nonexact_family_fallback(self):
        data=[event(0,True),event(1,True),event(2,False,breed='alaskan malamute')]
        result=match_events(data,table())
        self.assertEqual([r['method'] for r in result],['mouth_motion','mouth_motion','signature_visual_breed'])
        self.assertEqual(result[2]['breed_compatibility'],.65)

    def test_unknown_unrelated_or_absent_visual_evidence_abstains(self):
        for breed in (None,'unknown','chihuahua','unmapped breed'):
            result=match_events([event(0,True),event(1,True),event(2,breed=breed)],table())
            self.assertIsNone(result[2]['suggested_dog_id'])
        data=[event(0,True),event(1,True),event(2)];data[2]['candidates']={}
        self.assertEqual(match_events(data,table())[2]['reason'],'no_visible_candidate')

    def test_repeated_or_overlapping_views_are_not_independent_anchors(self):
        for overlap in (True,False):
            data=[event(0,True),event(1,True),event(2)]
            if overlap:data[1]['context_start_original_sample']=0
            else:data[1]['content_sha256']=data[0]['content_sha256']
            self.assertIsNone(match_events(data,table())[2]['suggested_dog_id'])

    def test_signature_hypotheses_cannot_update_the_frozen_bank(self):
        data=[event(0,True),event(1,True),event(2,vector=(math.cos(.15),math.sin(.15))),
              event(3,vector=(math.cos(.23),math.sin(.23)))]
        result=match_events(data,table())
        self.assertEqual(result[2]['method'],'signature_visual_breed')
        self.assertIsNone(result[3]['method'])

    def test_competing_mouths_and_signature_conflicts_abstain(self):
        data=[event(0,True)];data[0]['candidates'][2]=deepcopy(data[0]['candidates'][1])
        self.assertIsNone(match_events(data,table())[0]['method'])
        data=[event(0,True),event(1,True,vector=(0,1))]
        self.assertEqual(match_events(data,table())[1]['reason'],'mouth_signature_conflict')

    def test_signature_anchor_chain_cannot_drift(self):
        data=[event(0,True),event(1,True,vector=(math.cos(.1),math.sin(.1))),
              event(2,True,vector=(math.cos(.21),math.sin(.21)))]
        self.assertEqual(match_events(data,table())[2]['reason'],'mouth_signature_conflict')

    def test_acoustic_depth_is_reject_only_and_requires_consistent_anchor_calibration(self):
        data=[event(0,True),event(1,True),event(2)]
        for row in data:
            row['acoustic_level']=.1
            row['candidates'][1]['depth']=dict(metres=4.,frame_count=5,dispersion=.05)
        data[2]['acoustic_level']=.2
        data[2]['candidates'][1]['depth']=dict(metres=2.,frame_count=5,dispersion=.05)
        options=dict(enabled=True)
        result=match_events(data,table(),acoustic_depth=options)
        self.assertEqual(result[2]['method'],'signature_visual_breed')
        self.assertEqual(result[2]['visual_depth_metres'],2.)
        self.assertEqual(result[2]['acoustic_distance_metres'],2.)
        self.assertEqual(result[2]['distance_consistency'],1.)

        data[2]['candidates'][1]['depth']['metres']=8.
        rejected=match_events(data,table(),acoustic_depth=options)[2]
        self.assertIsNone(rejected['suggested_dog_id'])
        self.assertEqual(rejected['reason'],'acoustic_visual_distance_conflict')

        data[2]['candidates'][1]['depth']=None
        missing=match_events(data,table(),acoustic_depth=options)[2]
        self.assertIsNone(missing['suggested_dog_id'])
        self.assertEqual(missing['reason'],'acoustic_visual_distance_unavailable')

    def test_invalid_gates_and_event_order_rejected(self):
        for override in ({'unknown':1},{'signature_similarity':float('nan')},{'minimum_anchors':1}):
            with self.assertRaises(ValueError):gates(override)
        with self.assertRaises(ValueError):match_events([event(1),event(0)],table())
        for options in ({'enabled':'yes'},{'minimum_anchors':1},{'minimum_consistency':0},
                        {'minimum_signal_to_noise':101},{'unknown':1}):
            with self.assertRaises(ValueError):acoustic_depth_options(options)

    def test_constant_mouth_signal_does_not_confirm_barking(self):
        samples=[dict(time=i*.05,lip=.1,center=np.array([5.,5.]),radius=4.,tracklet_id='a') for i in range(12)]
        result=mouth_evidence(samples,11,lambda t:abs(math.sin(t*7)))
        self.assertEqual(result['score'],0.)
        self.assertTrue(result['available'])

    def test_audio_level_and_visual_depth_abstain_on_weak_clipped_or_unstable_evidence(self):
        rate=1000;t=np.arange(400)/rate
        signal=.2*np.sin(2*np.pi*50*t);noise=.005*np.sin(2*np.pi*37*t)
        self.assertGreater(acoustic_level(signal,noise,rate,2),.1)
        self.assertIsNone(acoustic_level(noise,noise,rate,2))
        self.assertIsNone(acoustic_level(np.ones(400),noise,rate,2))
        depth=visual_depth_evidence([4,4.1,3.9,4],2,.35)
        self.assertAlmostEqual(depth['metres'],4)
        self.assertIsNone(visual_depth_evidence([2,8,2,8],2,.35))

    def test_bounded_mouth_sampling_caps_dogs_and_keeps_contiguous_views(self):
        clocks=[SimpleNamespace(start=i*.05) for i in range(20)]
        observations=[]
        for index in range(20):
            rows=[dict(dog_id=dog,tracklet_id=f'track_{dog}',box=[10*dog,10,10*dog+100+dog,130])
                  for dog in range(1,7)]
            observations.append({'observations':rows})
        options=mouth_sampling_options(dict(enabled=True,max_frames_per_candidate=10,
            max_candidates_per_event=4,minimum_dog_box_pixels=64,total_crop_budget=64))
        selected=select_mouth_frames(list(range(20)),observations,clocks,
            {'start_seconds':.2,'end_seconds':.8},0.,{'width':1000,'height':720},options,64)
        self.assertEqual(len(selected),4)
        self.assertTrue(all(7<=len(indices)<=10 for indices in selected.values()))
        self.assertTrue(all(all(b-a==1 for a,b in zip(indices,indices[1:])) for indices in selected.values()))
        self.assertLessEqual(sum(map(len,selected.values())),64)

    def test_mouth_processing_failure_abstains_only_that_event(self):
        value=event(0);value['mouth_processing_failed']=True
        result=match_events([value],table())[0]
        self.assertIsNone(result['suggested_dog_id'])
        self.assertEqual(result['reason'],'mouth_processing_unavailable')
        for options in ({'enabled':'yes'},{'max_frames_per_candidate':6},
                        {'max_candidates_per_event':17},{'total_crop_budget':63},{'unknown':1}):
            with self.subTest(options=options),self.assertRaises(ValueError):mouth_sampling_options(options)


class VisualBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.inspected=dict(source_sha256='a'*64,video_frame_count=4,
            video_pts=[dict(index=i,pts=i,time_base='1/10',duration='1/10') for i in range(4)])
        spool=self.root/'spool.jsonl'
        spool.write_text(''.join(json.dumps(dict(frame=i,detections=[dict(track_id=7,box=[1,1,20,20],confidence=.8)]))+'\n' for i in range(4)))
        self.path=self.root/'bark.visual.jsonl'
        winners={7:dict(identity_id=50,breed=dict(name='husky',votes=4,known_votes=4))}
        write_observations(spool,self.path,winners,source_sha256='a'*64,frame_count=4,width=32,height=32)
        self.header,_,_,self.digest=read_observations(self.path,self.inspected)
        self.bark=dict(events=[dict(start_seconds=0.,end_seconds=.4)])
        self.value=dict(schema_version='bark_matching_v1',status='ready',source_sha256='a'*64,
            visual_sha256=self.digest,visual_run_id=self.header['run_id'],profile_scope='this_video_only',
            automatic_enrollment_enabled=False,physical_alignment_verified=False,calibration_status='uncalibrated',
            events=[dict(start_seconds=0.,end_seconds=.4,**dict(empty('fixture'),
                suggested_dog_id=1,method='mouth_motion',mouth_synchrony=.8))])
        self.stats=[dict(dog_id=1,breed='husky')]

    def tearDown(self):self.temp.cleanup()

    def test_original_track_is_separate_from_final_display_dog(self):
        _,rows,_,_=read_observations(self.path,self.inspected)
        self.assertEqual(rows[0]['observations'][0]['tracklet_id'],'track_7')
        self.assertEqual(rows[0]['observations'][0]['dog_id'],1)
        result=validate_matches(self.value,self.bark,self.inspected,self.path,self.stats)
        self.assertEqual(result[0]['suggested_dog_id'],1)

    def test_mismatched_source_clock_run_and_unknown_dog_rejected(self):
        for field,value in (('source_sha256','b'*64),('visual_run_id','0'*32),('automatic_enrollment_enabled',True)):
            invalid=dict(self.value,**{field:value})
            with self.assertRaises(ValueError):validate_matches(invalid,self.bark,self.inspected,self.path,self.stats)
        for key,value in (('start_seconds',.1),('suggested_dog_id',2),('suggested_dog_id',True),('mouth_synchrony',float('nan'))):
            invalid=deepcopy(self.value);invalid['events'][0][key]=value
            with self.assertRaises(ValueError):validate_matches(invalid,self.bark,self.inspected,self.path,self.stats)
        invalid=deepcopy(self.value);invalid['events'][0]['visual_depth_metres']=3
        invalid['events'][0]['suggested_dog_id']=None;invalid['events'][0]['method']=None
        with self.assertRaises(ValueError):validate_matches(invalid,self.bark,self.inspected,self.path,self.stats)

    def test_sidecar_frame_geometry_and_same_frame_identity_collisions_rejected(self):
        original=self.path.read_text();rows=[json.loads(x) for x in original.splitlines()]
        rows[1]['observations']*=2
        self.path.write_text('\n'.join(json.dumps(x) for x in rows))
        with self.assertRaises(ValueError):read_observations(self.path,self.inspected)
        self.path.write_text(original)
        wrong=dict(self.inspected,source_sha256='b'*64)
        with self.assertRaises(ValueError):read_observations(self.path,wrong)

    def test_depth_pro_bark_frames_bind_to_source_track_and_stay_private(self):
        spool=self.root/'depth-spool.jsonl'
        spool.write_text(''.join(json.dumps(dict(frame=i,detections=[dict(track_id=7,
            box=[1,1,20,20],confidence=.8)]))+'\n' for i in range(4)))
        depths=self.root/'depth.jsonl'
        depths.write_text(''.join(json.dumps(dict(frame=i,depths=(
            [dict(source_track_id=7,metres=3+i/10)] if i in (1,2) else [])))+'\n' for i in range(4)))
        path=self.root/'depth.visual.jsonl'
        winners={7:dict(identity_id=50,breed=dict(name='husky',votes=4,known_votes=4))}
        write_observations(spool,path,winners,source_sha256='a'*64,frame_count=4,width=32,height=32,
                           depth_spool=depths)
        header,rows,_,_=read_observations(path,self.inspected)
        self.assertEqual(header['depth_method'],'apple_depth_pro_bark_frames')
        self.assertNotIn('depth_metres',rows[0]['observations'][0])
        self.assertEqual(rows[1]['observations'][0]['depth_metres'],3.1)
        self.assertEqual(rows[2]['observations'][0]['depth_metres'],3.2)
        value=dict(self.value,visual_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            visual_run_id=header['run_id'],events=[dict(start_seconds=0.,end_seconds=.4,
                **dict(empty('fixture'),suggested_dog_id=1,method='signature_visual_breed',
                    signature_similarity=.99,breed_compatibility=.8,visual_depth_metres=3.1,
                    acoustic_distance_metres=3.2,distance_consistency=.97))])
        clean=validate_matches(value,self.bark,self.inspected,path,self.stats)
        self.assertEqual(clean[0]['visual_depth_metres'],3.1)

        bad=self.root/'bad-depth.jsonl'
        bad.write_text(''.join(json.dumps(dict(frame=i,depths=(
            [dict(source_track_id=99,metres=3)] if i==1 else [])))+'\n' for i in range(4)))
        with self.assertRaises(ValueError):
            write_observations(spool,self.root/'bad.visual.jsonl',winners,source_sha256='a'*64,
                               frame_count=4,width=32,height=32,depth_spool=bad)


class MatchingAPITests(unittest.TestCase):
    def test_opt_in_binding_and_bad_hint_preserve_video_and_bark_times(self):
        import shutil
        import subprocess
        import time
        from fastapi.testclient import TestClient
        from backend.app import create_app
        from backend.settings import Settings
        from backend.tests import test_av_api as fixtures
        from backend.tests.test_av_bark_results import window
        from backend.audio_visual.media import inspect_media
        from backend.audio_visual.bark_results import bark_analysis
        for enabled,forged in ((False,False),(True,False),(True,True)):
            with self.subTest(enabled=enabled,forged=forged), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);source=root/'timing-only.mp4'
                subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=size=32x32:rate=10',
                    '-f','lavfi','-i','sine=frequency=1000:sample_rate=16000','-t','0.4',
                    '-c:v','libx264','-threads','1','-c:a','aac',str(source)],check=True)
                config=root/'config.json';config.write_text('{}')
                stats=[dict(dog_id=1,name='Dog #1',breed='husky',votes=4,known_votes=4)]
                def render(job,update):
                    inspected=inspect_media(job.directory/'input.video')
                    spool=job.directory/'test-spool.jsonl'
                    spool.write_text(''.join(json.dumps(dict(frame=i,detections=[dict(track_id=7,
                        box=[1,1,20,20],confidence=.8)]))+'\n' for i in range(inspected['video_frame_count'])))
                    write_observations(spool,job.directory/'bark.visual.jsonl',
                        {7:dict(identity_id=7,breed=dict(name='husky',votes=4,known_votes=4))},
                        source_sha256=job.source_sha256,frame_count=inspected['video_frame_count'],width=32,height=32)
                    shutil.copyfile(job.directory/'input.video',job.directory/'result.mp4')
                    update(job,dog_statistics=stats)
                def processor(path,config,cancel):
                    metadata,events,_=fixtures.inferred_fixture(path,config,cancel)
                    metadata['config']['model']='panns';windows=[window('0','1',bark=.8)]
                    bark=bark_analysis(metadata,metadata['config'],windows)
                    header,_,_,digest=read_observations(path.parent/'bark.visual.jsonl',metadata)
                    metadata['bark_matching']=dict(schema_version='bark_matching_v1',status='ready',
                        source_sha256=metadata['source_sha256'],visual_sha256=digest,visual_run_id=header['run_id'],
                        profile_scope='this_video_only',automatic_enrollment_enabled=False,
                        physical_alignment_verified=False,calibration_status='uncalibrated',
                        events=[dict(start_seconds=e['start_seconds'],end_seconds=e['end_seconds'],
                            **dict(empty('fixture'),suggested_dog_id=2 if forged else 1,
                                method='mouth_motion',mouth_synchrony=.8)) for e in bark['events']])
                    return metadata,events,windows
                settings=Settings(token='f'*48,runtime=root/'jobs',weights=root/'unused.pt',
                    inference_python=Path('unused'),audio_visual_enabled=True,audio_visual_config=config,
                    bark_attribution_enabled=enabled)
                with TestClient(create_app(settings,renderer=render,audio_visual_processor=processor)) as client:
                    headers={'Authorization':'Bearer '+settings.token}
                    response=client.post('/jobs',content=source.read_bytes(),headers={**headers,'Content-Type':'application/octet-stream'})
                    self.assertEqual(response.status_code,202);jobid=response.json()['id']
                    for _ in range(400):
                        payload=client.get('/jobs/'+jobid,headers=headers).json()
                        if payload['status'] in ('ready','failed') and not client.app.state.manager.jobs[jobid].running:break
                        time.sleep(.01)
                    self.assertEqual(payload['status'],'ready',payload)
                    bark=payload['audio_visual']['bark_analysis'];self.assertEqual(bark['bark_count'],1)
                    self.assertEqual(bark['events'][0]['source_status'],'unknown')
                    if not enabled:self.assertNotIn('matching_status',bark)
                    elif forged:self.assertEqual(bark['matching_status'],'unavailable')
                    else:self.assertEqual(bark['events'][0]['attribution']['suggested_dog_id'],1)
                    self.assertEqual(client.get('/jobs/'+jobid+'/video',headers=headers).status_code,200)
                    self.assertEqual(client.get('/jobs/'+jobid).status_code,401)
                    self.assertFalse((settings.runtime/jobid/'bark.visual.jsonl').exists())
                    self.assertEqual(client.delete('/jobs/'+jobid,headers=headers).status_code,204)
