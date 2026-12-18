"""Weak AV caller ranking, without treating the top score as a verified label."""
from pathlib import Path
import sys,json,time,cv2,torch,numpy as np
p=Path(__file__).resolve().parent
sys.path.append(str(p))
from score import SyncNet,iou,crop
w=p/'work/diverse'

def valid(tr,e):
    a=15+(e['start']-e['peak'])//4
    z=16+(e['end']-1-e['peak'])//4
    strong={k:v for k,v in tr.items() if all(b and b[4]>=.29 for b in v[a:z])
            and np.mean([b[4] for b in v[a:z]])>=.52 and v[15][4]>=.45}
    # Suppress fragments contained within a larger detection.
    def separate(x,y):
        for b,c in zip(x[a:z],y[a:z]):
            inter=max(0,min(b[2],c[2])-max(b[0],c[0]))*max(0,min(b[3],c[3])-max(b[1],c[1]))
            if iou(b,c)>.35 or inter>.65*min((r[2]-r[0])*(r[3]-r[1]) for r in [b,c]): return False
        return True
    return {k:v for k,v in strong.items() if any(separate(v,o) for o in strong.values())}


def evaluate(folder,e,model,audio,fb,window):
    t=e['peak']
    tr=valid(json.loads((folder/'tracks'/f'{t}.json').read_text()),e)
    if len(tr)<2:return {}
    cap=cv2.VideoCapture(str(folder/'clips'/f'{t}.avi'))
    frames=[]
    for i in range(28):
        assert cap.grab()
        if i>=3:frames.append(cv2.cvtColor(cap.retrieve()[1],cv2.COLOR_BGR2GRAY))
    cap.release()
    samples=[]
    for k,v in tr.items():
        for moving in [True,False]:
            tiles=np.stack([crop(f,(v[n+3] or v[15]) if moving else v[15]) for n,f in enumerate(frames)])
            for j in (0,5,6,7,12):samples.append(tiles[j:j+13])
    x=torch.tensor(np.stack(samples),device='cuda')
    y=torch.tensor(audio[t*160-4336:t*160+4336].astype('f')/32768,device='cuda')
    m=torch.log(fb@torch.stft(y,512,160,window=window,center=False,return_complex=True).abs().square()+1e-6)
    m=(m-m.mean())/(m.std()+1e-5)
    logits=model(x,m.expand(len(x),-1,-1)).cpu().numpy().reshape(-1,2,5)
    ranks={}
    for k,z in zip(tr,logits):
        s=z[:,1:4].mean()
        con=s-z[:,[0,4]].mean()
        ranks[k]=[round(float(a),3) for a in [s,con,*z[:,1:4].mean(1)]]
    # jointly compare local audio spectrum and image to flag syndicated/repeated excerpts
    thumb=cv2.resize(frames[12],(24,14),interpolation=cv2.INTER_AREA)
    finger=cv2.resize(m.cpu().numpy(),(12,20),interpolation=cv2.INTER_AREA)
    np.save(folder/'sync'/f'{t}.npy',np.r_[thumb.flatten(),finger.flatten()])
    return ranks


@torch.inference_mode()
def main():
    net=SyncNet()
    net.load_state_dict(torch.load(p.parents[1]/'Animal_Vocalization_Approach2_data/dogasd/run_e100_1.0/best.pt',map_location='cpu',weights_only=True))
    net.eval().cuda()
    bins=np.floor(513*700*(10**np.linspace(np.log10(1+50/700),np.log10(1+8000/700),66)-1)/16000).astype(int)
    fb=torch.zeros(64,257,device='cuda')
    for j in range(64):
        a,b,c=bins[j:j+3]
        for k in range(a,c):fb[j,k]=(k-a)/max(1,b-a) if k<b else (c-k)/max(1,c-b)
    window=torch.hann_window(512,device='cuda')
    peaks={}
    audio={}
    for i in range(11):
        folder=w/str(i)
        (folder/'sync').mkdir(exist_ok=True)
        peaks[i]={e['peak']:e for e in json.loads((folder/'peaks.json').read_text())}
        audio[i]=np.memmap(folder/'audio.raw','<i2','r')
    seen=set()
    while True:
        done=(w/'tracked.flag').exists()
        for file in w.glob('*/tracks/*.json'):
            if file in seen: continue
            seen.add(file)
            folder=file.parents[1]
            i,t=int(folder.name),int(file.stem)
            dest=folder/'sync'/file.name
            if t not in peaks[i] or dest.exists():continue
            ranks=evaluate(folder,peaks[i][t],net,audio[i],fb,window)
            tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps(ranks))
            tmp.replace(dest)
        if done: break
        time.sleep(2)

if __name__=='__main__':main()
