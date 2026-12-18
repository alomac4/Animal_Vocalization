import json,cv2,numpy as np
from pathlib import Path
w=Path(__file__).parent/'work'
a=json.loads((w.parent/'base.json').read_text())
idx=np.load(w.parents[1]/'bark_review/cache/scores.npz')
known=json.loads((w.parent/'selected.json').read_text())+json.loads((w.parent/'check.json').read_text())
old=np.array([r[1] for r in known])
t=np.array([r[1] for r in a])
out=[]
for i in idx['idx']:
    if idx['peak'][i]<.55 or min(abs(old-i))<30:continue
    j=np.argmin(abs(t-i))
    if abs(t[j]-i)>165 or len(a[j])!=5:continue
    s,_,x,y,r=a[j]
    if not s+.35<i/100:continue
    out.append((s,int(i),x,y))
print(len(out))
result=[]
prev=None
for s,i,x,y in out:
    if s!=prev:
        cap=cv2.VideoCapture(str(w/f'v{s}.mp4'))
        prev=s
    n=round((i/100-s)*30)
    if n+5>=cap.get(7):continue
    cap.set(1,n-4)
    frames=[cap.read()[1] for _ in range(9)]
    f=frames[4]
    patch=cv2.getRectSubPix(f,(160,94),(x,y))
    j=len(result)
    result.append([s,i,x,y])
    if j%60==0:sheet=np.zeros((10*94,6*160,3),'uint8')
    cv2.putText(patch,str(j),(0,15),0,.5,(0,255,255),1)
    yy,xx=j%60//6*94,j%6*160
    sheet[yy:yy+94,xx:xx+160]=patch
    if j%60==59:cv2.imwrite(str(w/f'e{j//60}.jpg'),sheet)
cv2.imwrite(str(w/f'e{j//60}.jpg'),sheet)
(w/'extend.json').write_text(json.dumps(result))
