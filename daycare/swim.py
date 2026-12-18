from pathlib import Path
import numpy as np,cv2,json
work=Path(__file__).parent/'work'
cap=cv2.VideoCapture(str(work/'v10240.mp4'))
cap.set(1,527)
ref=cv2.cvtColor(cap.read()[1],cv2.COLOR_BGR2GRAY)[257:299,293:335]
templates=[cv2.resize(f,(sz,sz)) for f in [ref,ref[:,::-1]] for sz in [26,40,58]]
d=np.load(work.parents[1]/'bark_review/cache/scores.npz')
idx=d['idx']
for s in (8700,9500,2790,1835,2190,10240):
    c=cv2.VideoCapture(str(work/f'v{s}.mp4'))
    assert c.isOpened()
    ii=idx[(idx>100*(s+.3))&(idx<100*(s+c.get(7)/30-.3))]
    frames={}
    fr=-1
    out=[]
    for i in ii:
        t=round((i/100-s)*30)
        while fr<t+5:
            ok,f=c.read()
            assert ok
            fr+=1
            frames[fr]=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
            frames.pop(fr-11,None)
        best=(0,)
        for k in [0,-1,1]:
            a=frames[t+k][235:406,20:565]
            for temp in templates:
                _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(a,temp,cv2.TM_CCOEFF_NORMED))
                if score<=best[0]:continue
                r=len(temp)//2
                if a[y:y+2*r,x:x+2*r].std()<23:continue
                best=(score,x+20+r,y+235+r,r,k)
        if best[0]<.55:continue
        score,x,y,r,k=best
        tile=np.hstack([cv2.getRectSubPix(frames[t+z],(66,60),(x,y)) for z in [-5,k,5]])
        out.append([int(i),x,y,r,k,round(score,3)])
        cv2.imwrite(str(work/f't{i}.jpg'),tile)
    (work/f's{s}.json').write_text(json.dumps(out))
    print(s,len(out),flush=True)
