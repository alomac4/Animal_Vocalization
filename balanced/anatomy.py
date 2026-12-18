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
r=json.loads((w/'tiles.json').read_text())
t=np.memmap(w/'tiles.bin','uint8','r',shape=(len(r),252,252,3))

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
labels=['dog head','dog tail','dog hind legs','dog back','dog mouth']
groups={}
for i,row in enumerate(r):
    if row[-1]>=60 or w.name in ('test960','dense'):groups.setdefault(tuple(row[:2]),[]).append(i)
ids=[i for g in groups.values() for i in g[1::4]]
if '--small' in sys.argv:
    existing=set(ids)
    groups={}
    for i,row in enumerate(r):groups.setdefault(tuple(row[:2]),[]).append(i)
    ids=[i for g in groups.values() for i in g[1::4] if i not in existing]
print(len(ids),flush=True)
cv2.setNumThreads(1)
for j in range(0,len(ids),9):
    file=w/(f'small{j}.npz' if '--small' in sys.argv else f'anat{j}.npz')
    if file.exists():continue
    canvas=np.zeros((1008,1008,3),'uint8')
    batch=ids[j:j+9]
    for k,i in enumerate(batch):
        u,v=k%3*336,k//3*336
        canvas[v:v+336,u:u+336]=cv2.resize(t[i],(336,336))
    res=P(source=canvas,text=labels)[0]
    out=np.zeros((len(batch),len(labels),126,126),'uint8')
    if res.masks is not None:
        for (_,_,_,_,score,cls),mask in zip(res.boxes.data.cpu().numpy(),res.masks.data.cpu().numpy().astype('uint8')):
            small=cv2.resize(mask,(378,378),interpolation=cv2.INTER_NEAREST)
            for k in range(len(batch)):
                u,v=k%3*126,k//3*126
                part=small[v:v+126,u:u+126]
                if part.sum()>.7*small.sum():
                    o=out[k,int(cls)]
                    np.maximum(o,part*round(score*255),out=o)
    np.savez_compressed(file,ids=batch,m=out)
    if j%180==0:print(j,out.max((0,2,3)),flush=True)
