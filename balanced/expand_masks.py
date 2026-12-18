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
from ultralytics.models.sam.predict import SAM3SemanticPredictor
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
P=SAM3SemanticPredictor(overrides=dict(model=str(ckpt),task='segment',mode='predict',imgsz=1008,device=0,half=True,conf=.28,verbose=False,save=False,project=str(w)))

# Exact single-word CLIP tokens from the cached OWL-ViT CLIP vocabulary.
class Tokens:
    def __init__(self):
        self.v=json.loads(next((Path.home()/'.cache/huggingface/hub').glob('models--google--owlvit*/snapshots/*/vocab.json')).read_text('utf8'))
        assert len(self.v)==49408
    def __call__(self,text,context_length):
        if isinstance(text,str):text=[text]
        out=torch.zeros((len(text),context_length),dtype=torch.long)
        for j,phrase in enumerate(text):
            ids=[49406]+[self.v[word+'</w>'] for word in phrase.split()]+[49407]
            out[j,:len(ids)]=torch.tensor(ids)
        return out
if importlib.util.find_spec('clip') is None:
    clip=types.ModuleType('clip')
    clip.simple_tokenizer=types.SimpleNamespace(SimpleTokenizer=Tokens)
    sys.modules['clip']=clip
import time
v=w/'expand'
labels=['dog','dog head','dog mouth','dog lower jaw','dog neck']
cv2.setNumThreads(1)
begin,end=map(int,sys.argv[1:])
for j in range(begin,end,8):
    out=v/f'masks{j}.npz'
    if out.exists():continue
    anchors=[];keys=[]
    for i in range(j,min(j+8,end)):
        path=v/f'crop{i}.npz'
        for trial in range(180):
            if path.exists() and path.stat().st_size>1000:break
            time.sleep(1)
        with np.load(path) as f:tiles=f['anchors']
        for role,tr in enumerate(tiles):
            for k,im in enumerate(tr):
                anchors.append(im)
                keys.append([i,role,k])
    maps=np.zeros((len(keys),len(labels),128,128),'uint8')
    for h in range(0,len(keys),16):
        canvas=np.zeros((1008,1008,3),'uint8')
        batch=anchors[h:h+16]
        for k,im in enumerate(batch):
            x,y=k%4*252,k//4*252
            canvas[y:y+252,x:x+252]=im
        res=P(source=canvas,text=labels)[0]
        if res.masks is None:continue
        for box,mask in zip(res.boxes.data.cpu().numpy(),res.masks.data.cpu().numpy().astype('uint8')):
            a,b,c,d,score,cls=box
            u,vv=int((a+c)/504),int((b+d)/504)
            k=vv*4+u
            if k>=len(batch) or min(u,vv)<0 or max(u,vv)>=4:continue
            x,y=u*252,vv*252
            part=mask[y:y+252,x:x+252]
            if not part.any():continue
            part=cv2.resize(part,(128,128),interpolation=cv2.INTER_NEAREST)
            target=maps[h+k,int(cls)]
            np.maximum(target,part*round(score*255),out=target)
    np.savez_compressed(out,keys=keys,maps=maps)
    if j%80==0:print(j,(maps.max((2,3))>90).sum(0),flush=True)
