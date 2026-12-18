from pathlib import Path
import json,numpy as np,cv2
w=Path(__file__).parent/'work'
r=json.loads((w/'tiles.json').read_text())
t=np.memmap(w/'tiles.bin','uint8','r',shape=(len(r),252,252,3))
groups={}
for i,(eid,role,n,phase,*rest) in enumerate(r):
    if phase==0 and rest[-1]>80:groups.setdefault(eid+role,[]).append(i)
for j in range(0,len(groups),60):
    im=np.zeros((1000,1500,3),'uint8')
    for k,(key,ids) in enumerate(list(groups.items())[j:j+60]):
        x,y=k%10*150,k//10*166
        im[y:y+150,x:x+150]=cv2.resize(t[ids[len(ids)//2]],(150,150))
        cv2.putText(im,key,(x,y+163),0,.45,(255,255,255))
    cv2.imwrite(str(w/f'g{j}.jpg'),im)
