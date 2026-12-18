from pathlib import Path
import json,numpy as np,cv2,sys
p=Path(__file__).parent
w=p/'work'
r=json.loads((w/'tiles.json').read_text())
t=np.memmap(w/'tiles.bin','uint8','r',shape=(len(r),252,252,3))
m=np.load(w/'sample.npy') if '--sample' in sys.argv else np.load(p/'parts/features.npz')['masks']
seen=set()
tiles=[]
for i,(eid,role,n,phase,*_) in enumerate(r[:len(m)]):
    if phase or (eid,role) in seen or not m[i,3:].any():continue
    seen.add((eid,role))
    a=cv2.resize(t[i],(160,160))
    masks=np.unpackbits(m[i],axis=-1)[:,:,:126]
    cv2.drawContours(a,cv2.findContours(cv2.resize(masks[0],(160,160)),cv2.RETR_EXTERNAL,2)[0],-1,(255,255,255),1)
    for mask,c in zip(masks[1:],[(80,205,70),(45,75,245),(35,160,255),(245,110,110),(220,75,245)]):
        sel=cv2.resize(mask,(160,160))>0
        a[sel]=a[sel]*.36+np.array(c)*.64
    cv2.putText(a,eid+role,(3,15),0,.48,(255,255,255))
    tiles.append(a)
for j in range(0,len(tiles)-29,30):
    cv2.imwrite(str(w/f'check{j}.jpg'),np.array(tiles[j:j+30]).reshape(5,6,160,160,3).transpose(0,2,1,3,4).reshape(800,960,3))
