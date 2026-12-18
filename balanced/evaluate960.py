from pathlib import Path
import numpy as np,json,csv
p=Path(__file__).resolve().parent
d=p/'gpu960'
s=json.loads((d/'split.json').read_text())
events=list(map(json.loads,(p/'parts/index_500.jsonl').read_text().splitlines()))
test=s['test']
groups=[[test.index(i) for i in g] for g in s['groups'] if g[0] in test]
assert sorted(sum(groups,[]))==list(range(len(test)))
paired=np.array([events[i]['source']=='play' for i in test])
visual=paired&np.array([events[i]['method']=='visual_review' for i in test])
rng=np.random.default_rng(900)
weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=10000)
def report(x):
    vals=(weights@np.array([x[g].sum() for g in groups]))/(weights@np.array(list(map(len,groups))))
    return [float(x.mean()),*np.percentile(vals,[2.5,97.5]).tolist()]
summary={}
correlations={}
scores={}
for res in (240,960):
    for n in (250,500):
        runs=[];curves=[];alignment=[]
        for seed in (731,732,733):
            tag=str(n) if (res,seed)==(960,731) else f'{n}_{res}_{seed}'
            r=json.loads((d/f'run{tag}.json').read_text())
            with np.load(d/f'heldout{tag}.npz') as f:
                pred,truth,individual=f['pred'],f['truth'],f['scores']
                curves.append((pred*truth).mean(1))
                centered=individual-individual.mean(2,keepdims=True)
                align=(truth[:,None,:]*centered).mean(2)/(centered.std(2)+1e-6)
                alignment.append(align)
                assert abs(r['correlation']-curves[-1].mean())<.0001
            runs.append(r)
        key=f'{res}px_{n}'
        cor=correlations[key]=np.mean(curves,0)
        score=scores[key]=np.mean(alignment,0)
        wins=score[:,0]>score[:,1]
        summary[key]=dict(train=runs[0]['n'],heldout=len(test),mean_and_cluster_interval=report(cor),
            seed_correlations=[r['correlation'] for r in runs],mean_seconds=np.mean([r['seconds'] for r in runs]),
            template=runs[0]['baseline'],agreement_with_visual_proposals=int(wins[visual].sum()),visual_pairs=int(visual.sum()),
            agreement_with_all_proposals=int(wins[paired].sum()),all_pairs=int(paired.sum()))
    summary[f'{res}px_gain']=report(correlations[f'{res}px_500']-correlations[f'{res}px_250'])
for n in [250,500]:
    summary[f'upscale_gain_{n}']=report(correlations[f'960px_{n}']-correlations[f'240px_{n}'])
with (d/'review_scores.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['id','scene','proposal_source','caller_status','250_A_sync','250_B_sync','500_A_sync','500_B_sync'])
    for j,i in enumerate(test):
        e=events[i]
        writer.writerow([e['id'],e['scenario'],e['method'],'unknown']+[round(float(scores[f'960px_{n}'][j,k]),4) if k==0 or paired[j] else '' for n in [250,500] for k in [0,1]])
(d/'results.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=1))
