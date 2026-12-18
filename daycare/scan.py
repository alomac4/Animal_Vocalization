from pathlib import Path
import cv2, numpy as np, wave
work=Path(__file__).parent/'work'
src,=(Path.home()/'Downloads').glob('*Doggy Daycare*.mp4')
d=np.load(work.parents[1]/'bark_review/cache/scores.npz')
i,p,a=d['idx'],d['peak'],d['activity']
with wave.open(str(work/'audio.wav')) as f:
    x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
rms=np.sqrt(np.mean(x[:len(x)//160*160].reshape(-1,160).astype('f')**2,1))
if __name__=='__main__':
    rank=p[i]*np.sqrt(a[i])*np.maximum(1,rms[i])**.38
    cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,5])
    seen=[]
    for j in np.argsort(-rank):
        t=i[j]/100
        if any(abs(t-s)<8 for s in seen):continue
        if 8700<t<10300 or 2700<t<3470:continue
        seen.append(t)
        if len(seen)==150:break
    np.save(work/'times.npy',seen)
    for j,t in enumerate(seen):
        if j%50==0: im=np.zeros((900,800,3),'uint8')
        cap.set(0,t*1000)
        f=cv2.resize(cap.read()[1],(160,90),interpolation=cv2.INTER_AREA)
        cv2.putText(f,str(j),(0,87),0,.46,(0,255,255),1)
        y,u=j%50//5*90,j%5*160
        im[y:y+90,u:u+160]=f
        if j%50==49: cv2.imwrite(str(work/f'g{j//50}.jpg'),im)
