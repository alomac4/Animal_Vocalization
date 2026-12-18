"""Secondary AudioSet evidence on one second around each peak."""
import hashlib,json,torch,numpy as np
import torch.nn.functional as F
from pathlib import Path
p=Path(__file__).resolve().parent
w=p/'work/diverse'
path=p.parent/'backend/assets/audio/Cnn6.pth'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='8a17541944f2623a2a0164e072ac2f915dcedca99968083cc44bfbc7eb682275'
torch.set_num_threads(1)
state={k:v.cuda() for k,v in torch.load(path,weights_only=True,map_location='cpu')['model'].items()}

def bn(x,k):
    return F.batch_norm(x,*[state[k+'.'+a] for a in ['running_mean','running_var','weight','bias']])

@torch.inference_mode()
def predict(y):
    x=F.interpolate(torch.tensor(y,device='cuda').float()[:,None]/32768,scale_factor=2,mode='linear',align_corners=False)
    x=F.pad(x,(512,512),mode='reflect')
    spec=sum(F.conv1d(x,state['spectrogram_extractor.stft.conv_'+a+'.weight'],stride=320).square() for a in ['real','imag'])
    mel=10*torch.log10((spec.transpose(1,2)@state['logmel_extractor.melW']).clamp_min(1e-10))
    x=bn(mel[:,None].transpose(1,3),'bn0').transpose(1,3)
    for n in range(1,5):
        k=f'conv_block{n}.'
        x=F.avg_pool2d(bn(F.conv2d(x,state[k+'conv1.weight'],padding=2),k+'bn1').relu(),2)
    x=x.mean(3)
    x=x.amax(2)+x.mean(2)
    fc=lambda x,k:F.linear(x,state[k+'.weight'],state[k+'.bias'])
    z=fc(fc(x,'fc1').relu(),'fc_audioset').sigmoid()
    return torch.stack([z[:,[75,78]].amax(1),z[:,74],z[:,0]],1).cpu().numpy()

for i in [0,3,4,6,7,8,10,9,2,1]:
    folder=w/str(i)
    audio=np.memmap(folder/'audio.raw','<i2','r')
    peaks=[e['peak'] for e in json.loads((folder/'peaks.json').read_text())]
    out={}
    for j in range(0,len(peaks),48):
        group=peaks[j:j+48]
        y=np.stack([audio[t*160-8000:t*160+8000] for t in group])
        for t,z in zip(group,predict(y)):
            out[t]=[round(float(a),5) for a in z]
    (folder/'panns.json').write_text(json.dumps(out))
    print(i,len(out),np.round(np.percentile(list(out.values()),[25,50,75],axis=0)[:,0],3),flush=True)
