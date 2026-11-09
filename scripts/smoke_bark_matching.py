"""Real local GPU visual + CPU audio/TF matching through an ephemeral authenticated API.

No host configuration, live server, cloud build or owner benchmark is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def run(args):
    from fastapi.testclient import TestClient
    from backend.app import create_app
    from backend.settings import Settings
    from backend.audio_visual.application import analyze_upload
    from backend.audio_visual.media import inspect_media
    args.output.mkdir(parents=True,exist_ok=False)
    inspected=inspect_media(args.source)
    diagnostics={}
    def processor(source,config,cancel):
        result=analyze_upload(source,config,cancel)
        diagnostics.update(result[0].get('bark_matching',{}))
        return result
    with tempfile.TemporaryDirectory(prefix='bark-matching-api-') as folder:
        settings=Settings(token=secrets.token_urlsafe(48),runtime=Path(folder)/'jobs',
            weights=ROOT/'backend/assets/dog-openimages-aug-best.pt',
            breed_weights=ROOT/'backend/assets/breed-full-best.pt',inference_python=args.inference_python,
            audio_visual_enabled=True,audio_visual_config=args.config,bark_attribution_enabled=True,
            audio_visual_python=Path(sys.executable),device='cuda:0',imgsz=640,breed_imgsz=640,
            dog_batch=4,breed_batch=4,distance_enabled=False,process_timeout_seconds=600,
            max_duration_seconds=30,model_label='Experimental within-video bark matcher')
        headers={'Authorization':'Bearer '+settings.token}
        began=time.monotonic()
        with TestClient(create_app(settings,audio_visual_processor=None if args.isolated_audio else processor)) as client:
            assert client.get('/health').status_code==401
            response=client.post('/jobs',content=args.source.read_bytes(),headers={**headers,'Content-Type':'application/octet-stream'})
            assert response.status_code==202,response.text
            jobid=response.json()['id'];deadline=time.monotonic()+620
            while True:
                response=client.get('/jobs/'+jobid,headers=headers);response.raise_for_status();job=response.json()
                if job['status'] in ('ready','failed'):
                    realjob=client.app.state.manager.jobs[jobid]
                    if not realjob.running:break
                if time.monotonic()>deadline:raise RuntimeError('Smoke timeout')
                time.sleep(.2)
            if args.isolated_audio:
                diagnostics.update(status='ready' if job.get('audio_visual',{}).get('bark_analysis',{}).get('matching_status')=='experimental_suggestions' else 'unavailable', diagnostic_scope='publisher_validated_public_result')
            (args.output/'app-job.json').write_text(json.dumps(job,indent=2)+'\n')
            (args.output/'matching-diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
            if job['status']!='ready':raise RuntimeError('Actual visual GPU worker failed: '+str(job.get('error')))
            assert job['audio_visual']['status']=='ready'
            assert diagnostics.get('status')=='ready',diagnostics
            bark=job['audio_visual']['bark_analysis'];assert bark['matching_status']=='experimental_suggestions'
            known={d['dog_id'] for d in job['dog_statistics']}
            assert all(e['source_status']=='unknown' and (e['attribution']['suggested_dog_id'] is None or
                e['attribution']['suggested_dog_id'] in known) for e in bark['events'])
            assert client.get('/jobs/'+jobid+'/video',headers=headers).status_code==200
            assert client.get('/jobs/'+jobid+'/audio-visual/jsonl',headers=headers).status_code==200
            assert client.get('/jobs/'+jobid+'/audio-visual/jsonl').status_code==401
            assert client.delete('/jobs/'+jobid,headers=headers).status_code==204
            assert not realjob.directory.exists()
        assert not list(settings.runtime.iterdir())
    report=dict(source_sha256=inspected['source_sha256'],wall_seconds=time.monotonic()-began,
        real_visual_gpu_worker=True,real_audio_and_face_models=True,
        audio_runtime='isolated CPU audio and nested TF children' if args.isolated_audio else 'inline CPU audio for diagnostics; face model in isolated CPU TF child',
        bark_intervals=bark['bark_count'],suggestions=sum(e['attribution']['suggested_dog_id'] is not None for e in bark['events']),
        final_visual_dogs=len(known),authentication_and_exports_passed=True,retention_cleanup_passed=True,
        attribution_accuracy=None,native_phone_or_windows_validation=False)
    (args.output/'smoke-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','config','inference-python','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--isolated-audio',action='store_true')
    a=p.parse_args();run(a)
