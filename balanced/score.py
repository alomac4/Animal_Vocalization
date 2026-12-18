from pathlib import Path
import cv2,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,json,sys,time
w=Path(__file__).resolve().parent/'work'
cv2.setNumThreads(1)
torch.set_num_threads(2)
def block(i,o,s):
    return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.ReLU())
class SyncNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis=nn.Sequential(block(2,24,2),block(24,48,2),block(48,64,2),block(64,96,2),nn.AdaptiveAvgPool2d(1))
        self.vtime=nn.Sequential(nn.Conv1d(96,96,3,1,1),nn.ReLU(),nn.Conv1d(96,96,3,1,1),nn.ReLU())
        self.aud=nn.Sequential(block(1,24,(2,1)),block(24,48,(2,1)),block(48,64,(2,1)),block(64,96,(2,1)))
        self.fuse=nn.Sequential(nn.Conv1d(192,128,3,1,1),nn.ReLU(),nn.Dropout(.2),nn.Conv1d(128,128,3,1,1),nn.ReLU())
        self.head=nn.Linear(256,1)
        self.null=nn.Parameter(torch.zeros(1))
    def forward(self,x,audio):
        x=x[:,:,4:68,4:68].float()/255
        diff=torch.diff(x,dim=1,prepend=x[:,:1]).abs()
        dims=(1,2,3)
        z=torch.stack([(x-x.mean(dims,keepdim=True))/(x.std(dims,keepdim=True)+.001),diff/(diff.mean(dims,keepdim=True)+.001)],2)
        v=self.vtime(self.vis(z.flatten(0,1)).view(len(x),13,96).transpose(1,2))
        a=F.adaptive_avg_pool1d(self.aud(audio[:,None]).mean(2),13)
        h=self.fuse(torch.cat([v,a],1))
        return self.head(torch.cat([h.mean(2),h.amax(2)],1)).flatten()-self.null
def iou(a,b):
    x,y,r,t=a[:4]
    u,v,s,h=b[:4]
    inter=max(0,min(s,r)-max(x,u))*max(0,min(h,t)-max(y,v))
    return inter/max(1,(r-x)*(t-y)+(s-u)*(h-v)-inter)
def candidates(i):
    boxes=json.loads((w/f'b{i}.json').read_text())
    if any(len([b for b in group if b[4]>.38])<2 for group in boxes):return []
    tracks=[]
    for b in boxes[1]:
        if b[4]<.48 or max(b[2]-b[0],b[3]-b[1])<39:continue
        track=[max(group,key=lambda a:iou(a,b)) for group in boxes]
        if min(iou(b,a) for a in track)<.17:continue
        if not all(any(iou(a,z)<.33 and z[4]>.41 for z in g) for a,g in zip(track,boxes)):continue
        tracks.append(track)
    return tracks
def crop(f,b):
    x,y,r,t=b[:4]
    side=round(max(r-x,.6*(t-y),8))
    return cv2.resize(cv2.getRectSubPix(f,(side,side),((x+r)/2,y+.3*(t-y))),(72,72),interpolation=cv2.INTER_AREA)
def coords(track,n):
    return [np.interp(n,[8,11,13,16],vals) for vals in zip(*track)]
def samples(i,tracks):
    c=cv2.VideoCapture(str(w/f'p{i}.avi'))
    frames=[cv2.cvtColor(c.read()[1],cv2.COLOR_BGR2GRAY) for _ in range(25)]
    for track in tracks:
        for mode in [True,False]:
            z=np.stack([crop(f,coords(track,n) if mode else track[1]) for n,f in enumerate(frames)])
            for j in [0,5,6,7,12]:yield z[j:j+13]
if __name__=='__main__':
    model=SyncNet()
    model.load_state_dict(torch.load(w.parents[2]/'Animal_Vocalization_Approach2_data/dogasd/run_e100_1.0/best.pt',map_location='cpu',weights_only=True))
    model.eval().cuda()
    print(model.null.item(),flush=True)
    bins=np.floor(513*700*(10**np.linspace(np.log10(1+50/700),np.log10(1+8000/700),66)-1)/16000).astype(int)
    fb=torch.zeros(64,257,device='cuda')
    for j in range(64):
        a,b,c=bins[j:j+3]
        for k in range(a,c):fb[j,k]=(k-a)/max(1,b-a) if k<b else (c-k)/max(1,c-b)
    window=torch.hann_window(512,device='cuda')
    audio=np.memmap(w/'play.raw','<i2','r')
    ranks=json.loads((w/'rank.json').read_text())[:int(sys.argv[1])]
    pending=[i for i in ranks if not (w/f'q{i}.json').exists()]
    with torch.inference_mode():
        while pending:
            available=[i for i in pending if (w/f'b{i}.json').exists() and (w/f'b{i}.json').stat().st_size]
            if not available:time.sleep(2);continue
            for i in available:
                tracks=candidates(i)
                result=[]
                if tracks:
                    x=torch.tensor(np.stack(list(samples(i,tracks))),device='cuda')
                    y=torch.tensor(audio[i*160-4336:i*160+4336].astype('f')/32768,device='cuda')
                    m=torch.log(fb@torch.stft(y,512,160,window=window,center=False,return_complex=True).abs().square()+1e-6)
                    m=(m-m.mean())/(m.std()+1e-5)
                    scores=model(x,m.expand(len(x),-1,-1)).cpu().numpy().reshape(-1,2,5)
                    for tr,z in zip(tracks,scores):
                        s=z[:,1:4].mean()
                        contrast=s-z[:,[0,4]].mean()
                        result.append([round(float(s),3),round(float(contrast),3),tr])
                (w/f'q{i}.json').write_text(json.dumps(result))
                pending.remove(i)
            print(len(pending),flush=True)
