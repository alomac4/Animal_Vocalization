from pathlib import Path
import os,json
w=Path(__file__).resolve().parent/'work'
import sys
if '--test960' in sys.argv:
    w=w/'test960'
    sys.argv.remove('--test960')
if '--dense' in sys.argv:
    w=w/'dense'
    sys.argv.remove('--dense')
os.environ.update(TORCH_FORCE_WEIGHTS_ONLY_LOAD='1',YOLO_CONFIG_DIR=str(w/'yolo'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',HF_HUB_OFFLINE='1',MPLCONFIGDIR=str(w/'mpl'))
import numpy as np,cv2,torch
from ultralytics.models.sam.predict import SAM3Predictor
import sys,types,importlib.util
if importlib.util.find_spec('timm') is None:
    # Local inference-only equivalent of the two layers used by ViTDet.
    nn=torch.nn
    class Mlp(nn.Module):
        def __init__(self,in_features,hidden_features,act_layer,drop):
            super().__init__()
            self.fc1=nn.Linear(in_features,hidden_features)
            self.act=act_layer()
            self.fc2=nn.Linear(hidden_features,in_features)
        def forward(self,x):
            assert not self.training
            return self.fc2(self.act(self.fc1(x)))
    layers=types.ModuleType('timm.layers')
    layers.DropPath=nn.Identity
    layers.Mlp=Mlp
    sys.modules['timm.layers']=layers
ckpt=next((Path.home()/'.cache/huggingface/hub/models--facebook--sam3/snapshots').glob('*/sam3.pt'))
assert torch.cuda.is_available()
P=SAM3Predictor(overrides=dict(model=str(ckpt),task='segment',mode='predict',imgsz=1008,device=0,half=True,conf=.01,verbose=False,save=False,project=str(w)))
r=json.loads((w/'tiles.json').read_text())
t=np.memmap(w/'tiles.bin','uint8','r',shape=(len(r),252,252,3))
out=np.lib.format.open_memmap(w/'sil.npy','w+','uint8',(len(r),126,126))
cv2.setNumThreads(1)
for j in range(0,len(r),16):
    canvas=np.zeros((1008,1008,3),'uint8')
    prompts=[]
    for k,(*_,a,b,c,d,x,y,s) in enumerate(r[j:j+16]):
        u,v=k%4*252,k//4*252
        canvas[v:v+252,u:u+252]=t[j+k]
        prompts.append((np.array([a,b,c,d])-[x,y,x,y])*252/s+[u,v,u,v])
    res=P(source=canvas,bboxes=np.array(prompts,dtype='f'))[0]
    if res.masks is None: continue
    masks=res.masks.data.cpu().numpy().astype('uint8')
    for k,box in enumerate(prompts):
        u,v=k%4*252,k//4*252
        a,b,c,d=np.rint(box).astype(int)
        candidates=masks[:,v:v+252,u:u+252]
        overlap=masks[:,b:d,a:c].sum((1,2))
        iou=overlap/((d-b)*(c-a)+candidates.sum((1,2))-overlap)
        best=iou.argmax()
        if iou[best]>.155:
            out[j+k]=cv2.resize(candidates[best],(126,126),interpolation=cv2.INTER_NEAREST)
    if j%800==0:print(j,len(masks),out[j:j+16].mean(),flush=True)
out.flush()
