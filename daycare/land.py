from pathlib import Path
import json, numpy as np,cv2,wave
w=Path(__file__).parent/'work'
d=np.load(w.parents[1]/'bark_review/cache/scores.npz')
with wave.open(str(w/'audio.wav')) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
old=np.array([r[1] for r in json.loads((w.parent/'final.json').read_text())])
out=[]
for i in d['idx']:
    if 174000<i<349000 or 870000<i<1032500 or min(abs(old-i))<100:continue
    y=x[(i-16)*160:(i+18)*160].astype(float)
    if len(y)!=5440:continue
    z=np.abs(np.fft.rfft(y.reshape(-1,320)*np.hanning(320)))**2
    e=z[:,6:36].sum(1)
    q=(np.sort(e[5:12])[-3:].mean()/(1e7+np.percentile(e,20)))**.4*(e.sum()/z.sum())**.5*(e.max()/1e10)**.18
    out.append((q,int(i)))
selected=[]
for q,i in sorted(out,reverse=True):
    if all(abs(j-i)>260 for j in selected):selected.append(i)
    if len(selected)==180:break
(w/'land.json').write_text(json.dumps(selected))
cap=cv2.VideoCapture(str(next((Path.home()/'Downloads').glob('*Doggy Daycare*.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,5])
for j,i in enumerate(selected):
    if j%60==0:grid=np.zeros((810,864,3),'uint8')
    cap.set(0,i*10)
    a=cv2.resize(cap.read()[1],(144,81),interpolation=cv2.INTER_AREA)
    cv2.putText(a,str(j),(0,78),0,.5,(0,255,255),2)
    y,u=j%60//6*81,j%6*144
    grid[y:y+81,u:u+144]=a
    if j%60==59:cv2.imwrite(str(w/f'land{j//60}.jpg'),grid)
