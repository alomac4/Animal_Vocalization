import json,numpy as np,cv2,sys
from pathlib import Path
w=Path(__file__).parent/'work'
ranks=json.loads((w/'rank.json').read_text())
def ranked():
    rows=[]
    for k,i in enumerate(ranks):
        f=w/f'q{i}.json'
        if not f.exists() or not f.stat().st_size:continue
        r=json.loads(f.read_text())
        if not r:continue
        r.sort(key=lambda z:z[0]+.4*z[1],reverse=True)
        s,c,tr=r[0]
        margin=s+.4*c-max([0]+[a+.4*b for a,b,t in r[1:]])
        weight=s+.5*c+.3*margin-.00035*k
        rows.append((weight,i,s,c,margin,tr))
    return sorted(rows,reverse=True)
if __name__=='__main__':
    rows=ranked()
    print(len(rows),np.percentile([r[2] for r in rows],[25,50,75,90,98]),sum(r[2]>0 for r in rows))
    if len(sys.argv)<2:quit()
    for j,(_,i,s,c,m,tr) in enumerate(rows[:int(sys.argv[1])]):
        cap=cv2.VideoCapture(str(w/f'p{i}.avi'))
        frames=[cap.read()[1] for _ in range(18)]
        a,b,u,v,_=tr[1]
        center=frames[11].copy()
        cv2.rectangle(center,(a,b),(u,v),(0,255,255),3)
        tile=cv2.resize(center,(192,108),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,str(j),(1,14),0,.47,(0,255,255),1)
        tile=np.vstack([tile,np.hstack([cv2.resize(frames[n][y:h,x:l],(64,54)) for n,(x,y,l,h,p) in zip([8,11,16],[tr[0],tr[1],tr[3]])])])
        if j%30==0:sheet=np.zeros((972,960,3),'uint8')
        y,x=j%30//5*162,j%5*192
        sheet[y:y+162,x:x+192]=tile
        if j%30==29:cv2.imwrite(str(w/f'r{j//30}.jpg'),sheet)
    (w/'top.json').write_text(json.dumps([r[1] for r in rows]))
