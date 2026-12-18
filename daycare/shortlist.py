from pathlib import Path
import numpy as np,cv2,json
w=Path(__file__).parent/'work'
d=np.load(w.parents[1]/'bark_review/cache/scores.npz')
p=d['peak']
scores={i:q for f in w.glob('s*.json') for i,x,y,r,k,q in json.loads(f.read_text())}
rows=json.loads((w/'options.json').read_text())
def rank(j):
    s,i,x,y,r=rows[j]
    t=cv2.imread(str(w/f't{i}.jpg'),0)
    m=t[:,66:132].astype(float)
    return scores[i]+p[i]*.12+min(165,m.mean())*.001+min(33,*[abs(m-z).mean() for z in [t[:,:66],t[:,132:]]])*.002
order=sorted(range(96,len(rows)),key=rank,reverse=True)
ims=[cv2.imread(str(w/f'z{n}.jpg')) for n in range(35)]
for n,j in enumerate(order):
    if n%60==0:
        print(n,rank(j))
        a=np.zeros((10*111,6*135,3),'uint8')
    y,x=j%48//6*144,j%6*172
    u,v=n%60//6*111,n%6*135
    tile=cv2.resize(ims[j//48][y:y+144,x:x+172],(135,111))
    cv2.rectangle(tile,(0,0),(35,14),0,-1)
    cv2.putText(tile,str(n),(0,12),0,.44,(0,255,255),1)
    a[u:u+111,v:v+135]=tile
    if n%60==59 or n==len(order)-1:cv2.imwrite(str(w/f'b{n//60}.jpg'),a)
(w/'order.json').write_text(json.dumps(order))
