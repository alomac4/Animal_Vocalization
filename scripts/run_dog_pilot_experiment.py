"""Run the complete offline dense/sparse dog pilot, with actual CLI wall times.

No downloads, training, labels, publication or serving changes. Requires existing
reviewed weights and explicit local noncommercial research inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new
from scripts.prepare_dog_vocalizer_pilot import add_detector_resolution_argument,detector_resolution

ROOT=Path(__file__).resolve().parents[1]
SOURCES=['backend/audio_visual/dog_face.py','backend/audio_visual/mouth_motion.py',
    'backend/audio_visual/roi_tracking.py','backend/audio_visual/dog_bark.py',
    'backend/audio_visual/pilot_signals.py',
    'scripts/prepare_dog_vocalizer_pilot.py','scripts/run_dog_face_batch.py',
    'scripts/analyze_dog_vocalizer_pilot.py','scripts/prepare_dog_roi_sampling.py',
    'scripts/compare_dog_roi_sampling.py','scripts/run_dog_pilot_experiment.py']


def interpreter_path(path):
    # Resolving a venv executable symlink selects its base Python and loses the venv.
    path=Path(path).absolute()
    if not path.is_file() or not os.access(path,os.X_OK):
        raise ValueError('Expected existing executable isolated Python')
    return str(path)


def publish_empty_face_batch(manifest_path, output_path):
    manifest,digest=read_json(manifest_path)
    if manifest.get('crops')!=[]:raise ValueError('Cannot skip inference for nonempty crops')
    empty={'count':0,'first_invoke_seconds':None,'subsequent_invoke_seconds':[],'total_invoke_seconds':0}
    write_atomic_new(output_path,{'schema_version':'1.0','purpose':'noncommercial_research',
        'manifest_sha256':digest,'source_sha256':manifest['source_sha256'],'crops':[],
        'inference_executed':False,'reason':'no_observed_dog_crops_source_unknown',
        'worker_startup_and_allocation_seconds':0,'allocation_seconds':{},
        'model_runtime':{'face':empty,'landmarks':empty},'total_wall_seconds':0,
        'automatic_enrollment_enabled':False})


def run(args):
    imgsz=detector_resolution(args.detector_imgsz)
    if args.output.exists():raise ValueError('Experiment directory must be new')
    started=time.perf_counter();stages=[]
    snapshot={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES}
    # Logs live beside the new pilot; preparation itself requires the directory absent.
    args.output.parent.mkdir(parents=True,exist_ok=True)
    log_dir=args.output.parent/(args.output.name+'-logs');log_dir.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2')
    def stage(name,script,arguments,timeout):
        command=[sys.executable,str(ROOT/'scripts'/script),*[str(value) for value in arguments]]
        t=time.perf_counter()
        with (log_dir/(name+'.log')).open('x') as log:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        elapsed=time.perf_counter()-t
        if result.returncode:raise RuntimeError(f'{name} failed; local stage log retained')
        stages.append({'stage':name,'wall_seconds_including_cli_startup':elapsed,'exit_code':result.returncode})
    stage('prepare','prepare_dog_vocalizer_pilot.py',[
        '--source',args.source.resolve(),'--weights',args.weights.resolve(),
        '--audio-config',args.audio_config.resolve(),'--audio-stream-index',args.audio_stream_index,
        '--seconds',args.seconds,'--frames',args.frames,'--detector-imgsz',imgsz,'--output',args.output.resolve()],180)
    write_atomic_new(args.output/'experiment-protocol.json',{'schema_version':'1.0','purpose':'noncommercial_research',
        'source_snapshot_at_process_start':snapshot,'primary_python':sys.version.split()[0],
        'audio_stream_index':args.audio_stream_index,'audio_prefix_seconds':args.seconds,'requested_original_frames':args.frames,
        'mode':args.mode,'detector_imgsz':imgsz,'sparse_stride':6,'source_labels_used':False,'policy_frozen_before_alignment':True})
    prep,_=read_json(args.output/'preparation.json')
    if args.mode=='compare':
        face=args.output/'face-v2';face.mkdir()
        for index,manifest in enumerate(prep['face_batch_manifests']):
            stage(f'dense_face_{index}','run_dog_face_batch.py',['--manifest',manifest,'--models',args.models.resolve(),
                '--tensorflow-python',interpreter_path(args.tensorflow_python),'--output',face/f'face_predictions_{index:02d}.json'],200)
        stage('dense_analysis','analyze_dog_vocalizer_pilot.py',['--pilot',args.output.resolve(),'--face-results',face.resolve(),
            '--output',args.output.resolve()/'analysis-v3.json'],45)
    sparse=args.output/'sparse-v1'
    stage('sparse_selection','prepare_dog_roi_sampling.py',['--pilot',args.output.resolve(),'--output',sparse.resolve()],30)
    selection,_=read_json(sparse/'selection.json')
    if selection['selected_crops']:
        stage('sparse_face','run_dog_face_batch.py',['--manifest',sparse.resolve()/'face_batch_00.json',
            '--models',args.models.resolve(),'--tensorflow-python',interpreter_path(args.tensorflow_python),
            '--output',sparse.resolve()/'face_predictions_00.json'],200)
    else:
        publish_empty_face_batch(sparse/'face_batch_00.json',sparse/'face_predictions_00.json')
        stages.append({'stage':'sparse_face','wall_seconds_including_cli_startup':0,'exit_code':0,
            'skipped':True,'reason':'no_observed_dog_crops_source_unknown'})
    result_path=sparse/('comparison-v2.json' if args.mode=='compare' else 'analysis.json')
    comparison_args=['--pilot',args.output.resolve(),'--output',result_path.resolve()]
    if args.mode=='sparse':comparison_args.append('--sparse-only')
    stage('sparse_comparison' if args.mode=='compare' else 'sparse_analysis',
          'compare_dog_roi_sampling.py',comparison_args,45)
    after={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES}
    if after!=snapshot:raise ValueError('Experiment source changed while running')
    timings={row['stage']:row['wall_seconds_including_cli_startup'] for row in stages}
    shared=timings['prepare'];dense_only=shared+sum(value for name,value in timings.items() if name.startswith('dense_'))
    sparse_with_comparator=shared+sum(value for name,value in timings.items() if name.startswith('sparse_'))
    comparison,_=read_json(result_path)
    write_atomic_new(args.output/'experiment-complete.json',{'schema_version':'1.0','source_sha256':prep['source_sha256'],
        'source_snapshot_verified_unchanged':True,'stages':stages,'whole_experiment_wall_seconds':time.perf_counter()-started,
        'mode':args.mode,'dense_workflow_cli_wall_seconds_including_shared_preparation':dense_only if args.mode=='compare' else None,
        'sparse_workflow_plus_comparator_cli_wall_seconds_including_shared_preparation':sparse_with_comparator if args.mode=='compare' else None,
        'sparse_workflow_cli_wall_seconds':sparse_with_comparator if args.mode=='sparse' else None,
        'model_crops_dense':comparison['dense_model_crops'],'model_crops_sparse':comparison['sparse_model_crops'],
        'attribution_accuracy':None,'assigned_source_tracklet_id':None,'trusted_enrollment_enabled':False,
        'limitations':['CLI wall includes Python imports/model startup/cache I/O; not warmed throughput.',
            'Compare mode reads dense unverified outputs; sparse mode never reads/runs dense predictions.',
            'Shared preparation searches longer audio than the analyzed video sequence.',
            'No source or anatomical labels; no attribution accuracy, commercial clearance or GPU claim.']})
    print('Offline experiment completed; source labels remain unknown. See local completion report.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ['source','weights','audio-config','models','tensorflow-python','output']:
        parser.add_argument('--'+flag,required=True,type=Path)
    parser.add_argument('--audio-stream-index',required=True,type=int);parser.add_argument('--seconds',type=int,default=10)
    add_detector_resolution_argument(parser)
    parser.add_argument('--frames',type=int,default=48);parser.add_argument('--mode',choices=['compare','sparse'],default='compare');args=parser.parse_args()
    try:run(args)
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as exc:parser.exit(2,f'Dog pilot experiment failed: {exc}\n')


if __name__=='__main__':main()
