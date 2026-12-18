import cv2,json,numpy as np,wave
from pathlib import Path
w=Path(__file__).parent/'work'
rows=json.loads((w.parent/'selected.json').read_text())
bad=json.loads((w.parent/'exclude.json').read_text())
with wave.open(str(w/'audio.wav')) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
def sound(i):
    y=x[(i-11)*160:(i+15)*160].astype(float)
    z=np.abs(np.fft.rfft(y.reshape(-1,320)*np.hanning(320)))[:,1:121].reshape(13,40,3).mean(2)
    z=np.log1p(z)
    return np.hstack([z.mean(0),z.max(0),z.std(0)])
def shape(i):
    y=cv2.imread(str(w/f't{i}.jpg'),0)
    if y is None:return None
    z=cv2.resize(y[:,66:132],(15,15)).astype(float).flatten()
    return (z-z.mean())/max(15,z.std())
ref=np.array([sound(r[1]) for j,r in enumerate(rows) if j not in bad])
good=np.array([shape(r[1]) for j,r in enumerate(rows) if j not in bad and (w/f't{r[1]}.jpg').exists()])
old=np.array([r[1] for r in rows])
other=[]
for j,r in enumerate(json.loads((w/'options.json').read_text())):
    s,i,x0,y0,h=r
    if min(abs(old-i))<30:continue
    a=np.linalg.norm(ref-sound(i),axis=1)
    b=np.linalg.norm(good-shape(i),axis=1)
    other.append((np.sort(a)[:4].mean()*.7+np.sort(b)[:3].mean(),j,r))
ims=[cv2.imread(str(w/f'z{n}.jpg')) for n in range(35)]
out=[]
for score,j,r in sorted(other):
    if any(abs(z[1]-r[1])<30 for z in out):continue
    n=len(out)
    out.append(r)
    if n%60==0:a=np.zeros((10*111,6*135,3),'uint8')
    y,u=j%48//6*144,j%6*172
    v,t=n%60//6*111,n%6*135
    tile=cv2.resize(ims[j//48][y:y+144,u:u+172],(135,111))
    cv2.rectangle(tile,(0,0),(35,14),0,-1)
    cv2.putText(tile,str(n),(0,12),0,.44,(0,255,255),1)
    a[v:v+111,t:t+135]=tile
    if n%60==59:cv2.imwrite(str(w/f'h{n//60}.jpg'),a)
(w/'recover.json').write_text(json.dumps(out))
