from pathlib import Path
import numpy as np,cv2,json
work=Path(__file__).parent/'work'
rows=[]
for f in work.glob('s*.json'):
    s=int(f.stem[1:])
    c=cv2.VideoCapture(str(work/f'v{s}.mp4'))
    fr=-1
    for i,x,y,r,k,score in json.loads(f.read_text()):
        tile=cv2.imread(str(work/f't{i}.jpg'),0)
        mid=tile[:,66:132]
        if mid.mean()<108 or score<.63:continue
        if min(np.abs(mid.astype(float)-z).mean() for z in (tile[:,0:66],tile[:,132:]))<6:continue
        t=round((i/100-s)*30)
        while fr<t:
            assert c.grab()
            fr+=1
        a=cv2.resize(c.retrieve()[1],(172,96),interpolation=cv2.INTER_AREA)
        cv2.circle(a,(round(x*172/768),round(y*96/432)),6,(0,255,255))
        rows.append(([s,i,x,y,r],np.vstack([a,cv2.cvtColor(cv2.resize(tile,(172,48)),cv2.COLOR_GRAY2BGR)])))
rows.sort(key=lambda q:q[0][1])
print(len(rows))
(work/'options.json').write_text(json.dumps([q[0] for q in rows]))
for j,(data,b) in enumerate(rows):
    if j%48==0: sheet=np.zeros((8*144,6*172,3),'uint8')
    y,x=j%48//6*144,j%6*172
    cv2.putText(b,str(j),(0,16),0,.52,(0,255,255),2)
    sheet[y:y+144,x:x+172]=b
    if j%48==47 or j==len(rows)-1: cv2.imwrite(str(work/f'z{j//48}.jpg'),sheet)
