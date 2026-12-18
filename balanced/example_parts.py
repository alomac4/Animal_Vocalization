from pathlib import Path
import cv2,numpy as np,json
p=Path(__file__).parent
d=p/'parts'
with np.load(d/'features.npz') as f:m,frames,phase,crop=f['masks'],f['frame'],f['phase'],f['crop']
r=np.memmap(p/'work/tiles.bin','uint8','r',shape=(len(m),252,252,3))
events=list(map(json.loads,(d/'index_500.jsonl').read_text().splitlines()))
candidates=[]
for e in events:
    if 'B' not in e['feature_rows']:continue
    a,b=e['feature_rows']['A']
    sel=phase[a:b]==0
    mask=m[a:b][sel].any((2,3))
    if len(mask)<5 or not mask[:,3:].all() or phase[a]!=-1 or phase[b-1]!=1:continue
    candidates.append((mask.sum(1).mean()+crop[a,2]/300,e['id'],a,b))
print(sorted(candidates,reverse=True)[:8])
output=np.full((4*192,7*180,3),(37,27,20),'uint8')
colors=[(80,205,70),(45,75,245),(35,160,255),(245,110,110),(220,75,245)]
for row,(_,eid,a,b) in enumerate(sorted(candidates,reverse=True)[:4]):
    during=np.where(phase[a:b]==0)[0]+a
    for j,i in enumerate([a,*np.rint(np.linspace(during[0],during[-1],5)).astype(int),b-1]):
        tile=cv2.resize(r[i],(180,180))
        full=np.unpackbits(m[i],axis=-1,count=126)
        for mask,c in zip(full[1:],colors):
            sel=cv2.resize(mask,(180,180))>0
            tile[sel]=tile[sel]*.46+np.array(c)*.54
        cv2.drawContours(tile,cv2.findContours(cv2.resize(full[0],(180,180)),cv2.RETR_EXTERNAL,2)[0],-1,(60,220,255),1,cv2.LINE_AA)
        x,y=j*180,row*192
        output[y:y+176,x:x+180]=tile[:176]
        text=['event','after','before'][phase[i]]
        cv2.putText(output,f'{eid}   {text}   {frames[i]}',(x+6,y+188),0,.4,(225,225,225),1,cv2.LINE_AA)
cv2.imwrite(str(d/'sequences.jpg'),output)
