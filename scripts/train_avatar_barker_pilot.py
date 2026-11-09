"""100-epoch CPU feasibility head; never activates app source assignments."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def evaluate_frames(manifest, scores, split):
    rows=[]
    for frame in manifest['reference_frames']:
        if frame['split']!=split:continue
        indices=frame['sample_indices']
        ranked=sorted(indices,key=lambda i:(-scores[i],i))
        full=len(indices)==len(frame['candidate_boxes']) and len(indices)>=2
        top=ranked[0] if ranked else None
        margin=scores[ranked[0]]-scores[ranked[1]] if len(ranked)>=2 else None
        qualified=full and scores[top]>=.5 and margin>=.1
        rows.append({'clip':frame['clip'],'frame_index':frame['frame_index'],
            'candidate_count':len(frame['candidate_boxes']),'usable_candidates':len(indices),
            'top_candidate_reference_iou':manifest['samples'][top]['reference_iou'] if top is not None else None,
            'score_margin':margin,'qualified_diagnostic':qualified,
            'qualified_reference_match':manifest['samples'][top]['reference_iou']>=.5 if qualified else None,
            'assigned_dog_id':None})
    selected=[r for r in rows if r['qualified_diagnostic']]
    hits=sum(r['qualified_reference_match'] for r in selected)
    return {'annotated_frames':len(rows),'qualified_frames':len(selected),'qualified_reference_matches':hits,
        'qualified_reference_precision':hits/len(selected) if selected else None,
        'reference_match_coverage':hits/len(rows) if rows else None,'frames':rows}


def train(args):
    import numpy as np
    import torch
    if args.output.exists():raise ValueError('Training output must be new')
    path=args.features/'features.json';manifest=json.loads(path.read_text())
    fp=args.features/'features.npz'
    if hashlib.sha256(fp.read_bytes()).hexdigest()!=manifest['feature_sha256']:raise ValueError('Feature hash mismatch')
    with np.load(fp,allow_pickle=False) as saved:x=saved['features']
    if x.shape!=(len(manifest['samples']),2304) or len(x)>1024 or not np.isfinite(x).all():raise ValueError('Invalid feature dimensions')
    lookup={split:[i for i,s in enumerate(manifest['samples']) if s['split']==split and s['reference_correspondence_label'] is not None]
            for split in ('train','validation','test')}
    y=np.array([s['reference_correspondence_label'] if s['reference_correspondence_label'] is not None else -1 for s in manifest['samples']],dtype=np.float32)
    for split,indices in lookup.items():
        if not indices or set(y[indices])!={0,1}:raise ValueError('Each diagnostic split needs both reference correspondence classes')
    sources={split:{manifest['samples'][i]['source_id'] for i in indices} for split,indices in lookup.items()}
    if any(sources[a]&sources[b] for a,b in [('train','validation'),('train','test'),('validation','test')]):raise ValueError('Source leakage')
    torch.set_num_threads(2);torch.manual_seed(0);np.random.seed(0)
    mean=x[lookup['train']].mean(axis=0);std=np.maximum(x[lookup['train']].std(axis=0),.05)
    normalized=torch.from_numpy(((x-mean)/std).astype(np.float32));targets=torch.from_numpy(y)
    model=torch.nn.Linear(2304,1)
    # Unsupported/unseen directions must not acquire a random source preference.
    torch.nn.init.zeros_(model.weight);torch.nn.init.zeros_(model.bias)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.01)
    positives=float(y[lookup['train']].sum());negatives=len(lookup['train'])-positives
    pos_weight=torch.tensor(negatives/positives)
    args.output.mkdir(parents=True)
    started=time.perf_counter();history=[];best=None;best_loss=float('inf')
    status='incomplete'
    with (args.output/'progress.jsonl').open('x') as log:
        try:
            for epoch in range(1,101):
                if time.perf_counter()-started>1800:raise RuntimeError('Declared CPU pilot budget exhausted')
                model.train();optimizer.zero_grad()
                logits=model(normalized[lookup['train']]).flatten()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,targets[lookup['train']],pos_weight=pos_weight)
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                loss.backward();optimizer.step();model.eval()
                with torch.inference_mode():
                    val_logits=model(normalized[lookup['validation']]).flatten()
                    val_loss=float(torch.nn.functional.binary_cross_entropy_with_logits(val_logits,targets[lookup['validation']]))
                    val_acc=float(((val_logits>=0)==targets[lookup['validation']].bool()).float().mean())
                if val_loss<best_loss:
                    best_loss=val_loss;best={'epoch':epoch,'weight':model.weight.detach().numpy().copy(),'bias':model.bias.detach().numpy().copy()}
                row={'epoch':epoch,'epochs':100,'train_loss':float(loss.detach()),'validation_loss':val_loss,
                     'validation_reference_accuracy':val_acc,'elapsed_seconds':time.perf_counter()-started}
                history.append(row);line=json.dumps(row);print(line,flush=True);log.write(line+'\n');log.flush()
            status='complete'
        finally:
            (args.output/'run-state.json').write_text(json.dumps({'status':status,'epochs_completed':len(history),'epochs_requested':100})+'\n')
    with (args.output/'head.npz').open('xb') as handle:np.savez_compressed(handle,mean=mean,std=std,weight=best['weight'],bias=best['bias'])
    logits=((x-mean)/std)@best['weight'][0]+best['bias'][0]
    scores=(1/(1+np.exp(-np.clip(logits,-60,60)))).astype(float).tolist()
    report={'purpose':'nondeployed_active_barker_feasibility','status':status,'epochs_completed':len(history),
        'best_validation_epoch':best['epoch'],'checkpoint_sha256':hashlib.sha256((args.output/'head.npz').read_bytes()).hexdigest(),
        'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'feature_sha256':manifest['feature_sha256'],
        'source_partition':manifest['source_partition'],'source_group_counts':{k:len(v) for k,v in sources.items()},
        'sample_counts':{k:dict(Counter(int(y[i]) for i in v)) for k,v in lookup.items()},
        'validation':evaluate_frames(manifest,scores,'validation'),'test':evaluate_frames(manifest,scores,'test'),
        'policy':'two or more fully observed candidates; raw sigmoid >=0.5 and margin >=0.1; no threshold fitting',
        'all_sample_scores':scores,'training_wall_seconds':time.perf_counter()-started,
        'source_assignments_enabled':False,'release_source_minimum_met':False,'calibration_status':'uncalibrated',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations':['Nine source groups do not meet the prior12-group qualification requirement.',
            'Test sources with no usable detections remain in the frame denominator.',
            'Reference-nonsource labels do not independently establish silent-dog truth.',
            'Sparse frames are correlated within sources; no dense interval or persistent identity evaluation.',
            'No app assignment or source-confidence probability is enabled.']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':status,'epochs_completed':100,'best_epoch':best['epoch'],
        'test':{k:v for k,v in report['test'].items() if k!='frames'}}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();train(args)
