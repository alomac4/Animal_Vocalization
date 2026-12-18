"""Offline comparison. Per-track responses remain uncalibrated."""
from pathlib import Path
import numpy as np,torch,json,sys,time
from torch import nn
import torch.nn.functional as F
p=Path(__file__).resolve().parent
d=p/'expanded'
def normalized(y):
    y=y-y.mean(-1,keepdim=True)
    return y/torch.sqrt(y.square().mean(-1,keepdim=True)+1e-5)
class Isolated(nn.Module):
    def __init__(self):
        super().__init__()
        self.regions=nn.Sequential(nn.Conv2d(5,40,5,4,2,groups=5),nn.GroupNorm(5,40),nn.SiLU(),
            nn.Conv2d(40,60,3,2,1,groups=5),nn.GroupNorm(5,60),nn.SiLU(),nn.AdaptiveAvgPool2d(1))
        self.time=nn.Sequential(nn.Conv1d(85,64,3,padding=1,padding_mode='replicate'),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Dropout1d(.2),nn.Conv1d(64,48,3,padding=1,padding_mode='replicate'),nn.SiLU(),nn.Conv1d(48,1,1))
    def forward(self,pixels,motion):
        b,t=pixels.shape[:2]
        x=pixels.reshape(-1,5,64,64).float()/255
        visible=(x.amax((2,3))>0).float().view(b,t,5)
        vec=self.regions(x.contiguous(memory_format=torch.channels_last)).view(b,t,60)
        m=(motion/motion.new_tensor([5.,5.,3.,.5])).clamp(-3,3)
        z=torch.cat([vec,m.flatten(2),visible],-1)
        return self.time(z.transpose(1,2)).squeeze(1).float()
def load():
    blocks=[]
    for path in sorted((d/'features').glob('part*.npz')):
        with np.load(path) as f:blocks.append({k:f[k] for k in ['pixels','motion','present','audio_db','event']})
    ids=np.concatenate([b['event'] for b in blocks]).tolist()
    assert ids==[f'B{i:03}' for i in range(1,1501)]
    return [torch.from_numpy(np.concatenate([b[k] for b in blocks])).cuda() for k in ['pixels','motion','present','audio_db']]
def main():
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    pix,mov,present,db=load()
    audio=normalized(db)
    splits=json.loads((d/'split.json').read_text())
    test=torch.tensor(splits['test'],device='cuda')
    full='--full' in sys.argv
    if full:sys.argv.remove('--full')
    manual=len(sys.argv)>1
    path=d/('reviewed_runs' if manual else 'pilot')
    if full:path=path/'full'
    path.mkdir(parents=True,exist_ok=True)
    verified=torch.full_like(present,-1,dtype=torch.float32)
    if manual:
        rows=list(map(json.loads,(d/'barks_1500.jsonl').read_text().splitlines()))
        for r in json.loads(Path(sys.argv[1]).read_text()):
            i=int(r['id'][1:])-1
            assert 0<=i<1500 and r['id']==rows[i]['id'] and r['peak_cs']==rows[i]['peak_cs']
            if r.get('verified') is not True:continue
            for j,role in enumerate('AB'):
                if r.get(role,'unknown')=='unknown':continue
                assert present[i,j]
                verified[i,j]={'barking':1,'reaction_silent':0,'silent':0}[r[role]]
    history=[]
    for size in [250,500,1500]:
        train=torch.tensor(splits['train'+str(size)],device='cuda')
        if full:train=torch.arange(size,device='cuda')
        for seed in (731,732,733):
            torch.manual_seed(seed)
            net=Isolated().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.015,fused=True)
            steps=220
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
            def forward(idx):
                score=net(pix[idx].flatten(0,1),mov[idx].flatten(0,1)).reshape(len(idx),2,12)
                return score,normalized(torch.logsumexp(score.masked_fill(~present[idx,:,None],-80)*3,dim=1)/3)
            start=time.time()
            labeled=train[(verified[train]>=0).any(1)]
            for step in range(steps):
                idx=train[torch.randint(len(train),(24,),device='cuda')]
                if len(labeled):idx[:4]=labeled[torch.randint(len(labeled),(4,),device='cuda')]
                opt.zero_grad(set_to_none=True)
                score,curve=forward(idx)
                target=audio[idx]
                loss=1-(curve*target).mean()
                # Synthetic delayed-response control, with no wrap-around frames.
                aligned=(normalized(curve[:,2:])*normalized(target[:,2:])).mean(1)
                lagged=(normalized(curve[:,2:])*normalized(target[:,:-2])).mean(1)
                loss=loss+.2*F.relu(.15+lagged-aligned).mean()
                if len(labeled):
                    # Per-dog binary targets allow multiple callers and omit unknowns.
                    logits=score.mean(-1)
                    valid=verified[idx]>=0
                    loss=loss+.7*F.binary_cross_entropy_with_logits(logits[valid],verified[idx][valid])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1)
                opt.step()
                schedule.step()
            if full:
                torch.save(net.state_dict(),path/f'isolated{size}_{seed}.pt')
                history.append(dict(size=size,seed=seed,steps=steps,verified_training_tracks=int((verified[train]>=0).sum())))
                continue
            net.eval()
            with torch.no_grad():
                responses,pred=forward(test)
                swapped=net(pix[test].flip(1).flatten(0,1),mov[test].flip(1).flatten(0,1)).reshape(len(test),2,12)
                assert torch.allclose(swapped.flip(1),responses,atol=1e-4)
                y=audio[test]
                corr=(pred*y).mean(1)
                baseline=(normalized(audio[train].mean(0))*y).mean(1)
                sync=(normalized(responses)*y[:,None,:]).mean(2).masked_fill(~present[test],float('nan'))
                result=dict(size=size,train=len(train),test=len(test),steps=steps,seed=seed,seconds=round(time.time()-start,2),verified_training_tracks=int((verified[train]>=0).sum()),gpu=torch.cuda.get_device_name(),timing=float(corr.mean()),template=float(baseline.mean()))
                assert torch.isfinite(corr).all()
                history.append(result)
                print(result,flush=True)
                np.savez(path/f'eval{size}_{seed}.npz',corr=corr.cpu().numpy(),sync=sync.cpu().numpy(),test=test.cpu().numpy())
                torch.save(net.state_dict(),path/f'isolated{size}_{seed}.pt')
    (path/'runs.json').write_text(json.dumps(history,indent=2))
if __name__=='__main__':main()

