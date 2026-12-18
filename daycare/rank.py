import numpy as np,cv2,json
from pathlib import Path
work=Path(__file__).parent/'work'
d=np.load(work.parents[1]/'bark_review/cache/scores.npz')
a=[]
for f in work.glob('s*.json'):
    for i,x,y,r,k,score in json.loads(f.read_text()):
        tile=cv2.imread(str(work/f't{i}.jpg'),0)
        z=tile[:,66:132]
        prev,nxt=tile[:,:66],tile[:,132:]
        if z.mean()<110:continue
        motion=min(np.abs(z.astype(float)-j).mean() for j in (prev,nxt))
        rank=score+.08*d['peak'][i]+min(motion,30)*.002
        a.append((rank,i,x,y,r,tile))
a.sort(reverse=True,key=lambda r:r[0])
for j,(_,i,x,y,r,tile) in enumerate(a[:500]):
    if j%100==0: sheet=np.zeros((20*60,5*198),'uint8')
    yy,xx=j%100//5*60,j%5*198
    cv2.putText(tile,str(j),(1,12),0,.42,0,2)
    cv2.putText(tile,str(j),(1,12),0,.42,255,1)
    sheet[yy:yy+60,xx:xx+198]=tile
    if j%100==99:cv2.imwrite(str(work/f'pick{j//100}.jpg'),sheet)
(work/'rank.json').write_text(json.dumps([list(q[1:5]) for q in a]))
