"""Offline weak supervision. No caller annotations used as targets."""
import json,sys,time,math
from pathlib import Path
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
root=Path(__file__).resolve().parent
out=root/'gpu960'
def layer(a,b,k=3,s=2,p=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,p,bias=False),nn.BatchNorm2d(b),nn.SiLU())
def norm(x):
    x=x-x.mean(-1,keepdim=True)
    return x/(x.square().mean(-1,keepdim=True)+1e-5).sqrt()
class Predictor(nn.Module):
    def __init__(self,resolution=960):
        super().__init__()
        self.resolution=resolution
        stride=resolution//60
        self.stem=nn.Sequential(layer(1,16,stride,stride,0),layer(16,24,3,1))
        self.body=nn.Sequential(layer(30,32),layer(32,48),layer(48,64),nn.AdaptiveAvgPool2d(1))
        self.temporal=nn.Sequential(nn.Conv1d(96,64,3,padding=1,padding_mode='replicate'),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Dropout1d(.15),nn.Conv1d(64,48,3,padding=1,padding_mode='replicate'),nn.SiLU(),nn.Conv1d(48,1,1))
    def forward(self,im,parts,movement,valid):
        batch=im.size(0)
        x=im.reshape(-1,1,252,252).half()/127.5-1
        x=F.interpolate(x,(self.resolution,self.resolution),mode='bilinear',align_corners=False)
        x=self.stem(x.contiguous(memory_format=torch.channels_last))
        z=parts.reshape(-1,6,60,60).half()/255
        x=self.body(torch.cat([x,z],1).contiguous(memory_format=torch.channels_last))
        x=torch.cat([x.view(batch*2,12,64),movement.view(batch*2,12,32)],-1)
        dog=self.temporal(x.transpose(1,2)).reshape(batch,2,12).float()
        dog=dog.masked_fill(~valid[:,:,None],-100)
        return norm(torch.logsumexp(dog*3,1)/3),dog
def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    split=json.loads((out/'split.json').read_text())
    with np.load(root/'work/gpu_input.npz') as f:
        im,parts,mov,valid,audio=[torch.from_numpy(f[k]).cuda() for k in ('im','parts','movement','valid','audio')]
    audio=norm(audio)
    test=torch.tensor(split['test'],device='cuda')
    def predict(model,i):
        with torch.autocast('cuda',dtype=torch.float16):
            return model(im[i],parts[i],mov[i],valid[i])
    jobs=[(960,731,m) for m in (sys.argv[1:] or ['250','500'])]
    if sys.argv[1:]==['repeat']:
        jobs=[(res,seed,m) for seed in [731,732,733] for res in [240,960] if (res,seed)!=(960,731) for m in ['250','500']]
    for res,seed,mode in jobs:
        final=mode.startswith('full')
        size=int(mode.removeprefix('full'))
        indices=list(range(size)) if final else split['train'+mode]
        train=torch.tensor(indices,device='cuda')
        tag=mode if (res,seed)==(960,731) else f'{mode}_{res}_{seed}'
        torch.manual_seed(seed)
        model=Predictor(res).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01,fused=True)
        epochs=12
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
        scaler=torch.amp.GradScaler('cuda',init_scale=1024)
        print(tag,len(indices),sum(p.numel() for p in model.parameters()),flush=True)
        hist=[]
        start=time.time()
        for epoch in range(epochs):
            model.train()
            losses=[]
            for i in train[torch.randperm(len(train),device='cuda')].split(12):
                opt.zero_grad(set_to_none=True)
                pred,dog=predict(model,i)
                loss=1-(pred*audio[i]).mean()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),2)
                scaler.step(opt)
                scaler.update()
                losses.append(loss.detach())
            sched.step()
            corr=1-torch.stack(losses).mean().item()
            assert math.isfinite(corr)
            hist.append(corr)
            print(mode,epoch+1,round(corr,4),round(time.time()-start,1),flush=True)
        model.eval()
        result={'run':mode,'n':len(indices),'seed':seed,'training_correlations':hist,'seconds':time.time()-start,'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
        if not final:
            with torch.no_grad():
                preds,scores=zip(*(predict(model,i) for i in test.split(12)))
                pred=torch.cat(preds)
                scores=torch.cat(scores)
                assert torch.isfinite(pred).all()
                corr=(pred*audio[test]).mean(1)
                base=norm(audio[train].mean(0))
                result.update(correlation=corr.mean().item(),baseline=(base*audio[test]).mean().item())
                np.savez(out/f'heldout{tag}.npz',pred=pred.cpu().numpy(),scores=scores.cpu().numpy(),truth=audio[test].cpu().numpy(),base=base.cpu().numpy())
        result['resolution']=res
        torch.save(model.state_dict(),out/f'motion{tag}.pt')
        (out/f'run{tag}.json').write_text(json.dumps(result,indent=2))
        print(result,flush=True)
if __name__=='__main__':main()
