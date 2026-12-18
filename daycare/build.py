from pathlib import Path
import json, wave, cv2, numpy as np, sys, subprocess
from scipy.signal import butter,sosfiltfilt
root=Path(__file__).resolve().parent
w=root/'work'
with wave.open(str(w/'audio.wav')) as f:
    assert f.getframerate()==16000 and f.getnchannels()==1
    audio=np.frombuffer(f.readframes(f.getnframes()),'<i2')
sos=butter(3,[270,4100],fs=16000,btype='band',output='sos')
def bounds(i):
    y=sosfiltfilt(sos,audio[(i-40)*160:(i+41)*160])
    e=np.sqrt(np.mean(y.reshape(-1,160)**2,1))
    e=np.convolve(e,[.25,.5,.25],'same')
    k=34+e[34:49].argmax()
    noise=np.percentile(e[3:-3],15)
    threshold=noise+.16*(e[k]-noise)
    def edge(direction):
        for j in range(k+direction*3, k+direction*(23 if direction<0 else 29),direction):
            if e[j]<=threshold and e[j+direction]<=threshold:return j
        return k+direction*(14 if direction<0 else 20)
    return int(i+min(38,edge(-1))-40),int(i+max(44,edge(1))-39)
def track(row,frames,lo,hi):
    s,i,*p=row
    t=round(i*.3)
    if len(p)>3:
        a,b,c,d,e,f,r=p
        return [(np.interp(n-t,[-4,0,4],[a,c,e])*3.2,np.interp(n-t,[-4,0,4],[b,d,f])*3.2,r*3.5) for n in range(lo,hi)]
    x,y,r=p
    centers={t:(x,y,max(21,r+7))}
    for step in [1,-1]:
        for n in range(t+step,hi if step>0 else lo-1,step):
            u,v,h=centers[n-step]
            old=cv2.getRectSubPix(frames[n-step],(2*r,2*r),(u,v))
            patch=cv2.getRectSubPix(frames[n],(2*r+20,2*r+20),(u,v))
            _,score,_,(dx,dy)=cv2.minMaxLoc(cv2.matchTemplate(patch,old,cv2.TM_CCOEFF_NORMED))
            centers[n]=(int(np.clip(u+dx-10,x-22,x+22)),int(np.clip(v+dy-10,y-22,y+22)),h)
    return [centers[n] for n in range(lo,hi)]
def box(u,v,r):
    return [max(0,round(u-r)),max(0,round(v-r)),min(768,round(u+r)),min(432,round(v+r))]
rows=json.loads((root/'final.json').read_text())
qa='--qa' in sys.argv
events=[]
last=None
for j,row in enumerate(rows):
    s,i=row[:2]
    l,h=bounds(i)
    # Curated times override automatic estimates independently for each caller.
    # This allows separate tracks to share some or all of their frames.
    if isinstance(row[-1],dict):
        timing=row[-1]
        l,h=timing['start_cs'],timing['end_cs']
        row=row[:-1]
    assert l<=i<h
    lo,hi=l*3//10,(h*3+9)//10
    if last!=s:
        cap=cv2.VideoCapture(str(w/f'v{s}.mp4'))
        assert abs(cap.get(5)-30)<.01
        fr=s*30-1
        frames={}
        last=s
    if lo-fr>90:
        cap.set(1,lo-s*30)
        fr=lo-1
    while fr<hi-1:
        assert cap.grab()
        fr+=1
        if fr>=lo:frames[fr]=cap.retrieve()[1]
    coords=[box(*p) for p in track(row,frames,lo,hi)]
    dog={3780:'tan dog with dark muzzle',5310:'brown dog on left',11100:'white dog in front'}.get(s,'swimmer in yellow box')
    events.append(dict(id=f'D{j:03}',proxy=s,peak_cs=i,dog=dog,start_sample=l*441,end_sample=h*441,first_frame=lo,end_frame=hi,head_xyxy=coords))
    if qa:
        if j%40==0:sheet=np.zeros((10*110,4*242,3),'uint8')
        y,x=j%40//4*110,j%4*242
        for k,n in enumerate([lo,hi-1]):
            f=frames[n].copy()
            a,b,c,d=coords[n-lo]
            cv2.rectangle(f,(a,b),(c,d),(0,255,255),4)
            sheet[y:y+68,x+k*121:x+k*121+121]=cv2.resize(f,(121,68),interpolation=cv2.INTER_AREA)
        for k,n in enumerate(np.linspace(lo,hi-1,5).round().astype(int)):
            a,b,c,d=coords[n-lo]
            sheet[y+68:y+110,x+32+k*42:x+74+k*42]=cv2.resize(frames[n][b:d,a:c],(42,42))
        cv2.putText(sheet,str(j),(x,y+92),0,.46,(0,255,255),1)
        if j%40==39 or j==len(rows)-1:cv2.imwrite(str(w/f'check{j//40}.jpg'),sheet)
    frames={n:f for n,f in frames.items() if n>=hi-12}
(w/'events.json').write_text(json.dumps(events))
print(len(events))
