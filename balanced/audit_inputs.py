from pathlib import Path
import json,numpy as np,cv2,torch,sys
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
from train960 import Predictor
w=p/'work/test960'
if '--dense' in sys.argv:w=p/'work/dense'
events=json.loads((w/'events.json').read_text())
with np.load(w/'features.npz') as f:d=dict(f)
tiles=np.memmap(w/'tiles.bin','uint8','r',shape=(len(d['frame']),252,252,3))
items=[(e,role,a,b) for e in events for role,(a,b) in e['tracks'].items()]
N=len(items)
im=np.zeros((N,12,252,252),'uint8')
parts=np.zeros((N,12,6,60,60),'uint8')
movement=np.zeros((N,12,32),'f')
audio=np.zeros((N,12),'f')
for i,(e,role,a,b) in enumerate(items):
    ix=np.arange(a+1,b-1)
    assert len(ix)==12 and (d['role'][ix]==role).all() and (d['event'][ix]==e['id']).all()
    audio[i]=20*np.log10(1e-5+d['audio_rms'][ix])
    for k,n in enumerate(ix):
        im[i,k]=cv2.cvtColor(tiles[n],cv2.COLOR_BGR2GRAY)
        for l,m in enumerate(np.unpackbits(d['masks'][n],axis=-1,count=126)):
            parts[i,k,l]=cv2.resize(m*255,(60,60),interpolation=cv2.INTER_AREA)
    motion=d['motion'][ix]*126/d['crop'][ix,2,None,None]
    lower=d['lower_face_residual'][ix,None]
    movement[i]=np.column_stack([np.nan_to_num(motion.reshape(12,18)/5).clip(-3,3),np.isfinite(motion[:,:,0]),np.nan_to_num(lower*20).clip(0,3),np.isfinite(lower),parts[i].mean((-2,-1))/255])
# The network shares a per-dog scorer. Run one actual dog per slot pair,
# leaving the other invalid, so crowded frames can use every available dog.
torch.set_num_threads(2)
inputs=[torch.from_numpy(v).cuda() for v in [im,parts,movement]]
with torch.inference_mode():
    for name in ['250','500']:
        model=Predictor()
        model.load_state_dict(torch.load(p/'gpu960'/f'motionfull{name}.pt',map_location='cpu',weights_only=True))
        model.cuda().eval()
        ablation={}
        mask=torch.nn.functional.interpolate(inputs[1][:,:,0].float(),(252,252),mode='bilinear')>127
        for mode in ['baseline','background_static','pixels_static','features_static','head_pixels_static']:
            image,seg,features=inputs
            if mode=='background_static':image=torch.where(mask,image,image[:,6:7])
            if mode=='pixels_static':image=image[:,6:7].expand_as(image)
            if mode=='head_pixels_static':
                head=torch.nn.functional.interpolate(seg[:,:,1].float(),(252,252),mode='bilinear')>127
                image=torch.where(head,image[:,6:7],image)
            if mode=='features_static':
                features=features[:,6:7].expand_as(features)
                seg=seg[:,6:7].expand_as(seg)
            result=[]
            for start in range(0,N,12):
                values=[v[start:start+12] for v in [image,seg,features]]
                valid=torch.tensor([[True,False]],device='cuda').expand(len(values[0]),2)
                with torch.autocast('cuda',dtype=torch.float16):
                    _,scores=model(*(torch.stack([v,torch.zeros_like(v)],1) for v in values),valid)
                result.extend(scores[:,0].cpu().numpy().tolist())
            ablation[mode]=result
        (w/f'audit{name}.json').write_text(json.dumps({str(e['peak'])+role:{k:v[i] for k,v in ablation.items()} for i,(e,role,_,_) in enumerate(items)}))
