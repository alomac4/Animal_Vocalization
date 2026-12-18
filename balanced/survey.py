from pathlib import Path
import cv2,numpy as np,json,sys
w=Path(__file__).parent/'work'
data=np.load(w/'scores.npy')
src=Path.home()/'Downloads/Dogs Playing for 7 Hours.mp4'
cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,6])
lo,hi=map(int,sys.argv[1:])
ii,q=data[:,0],data[:,3]
out=[]
for j in np.argsort(-q):
    if not lo*100<=ii[j]<hi*100 or any(abs(i-ii[j])<1000 for i in out):continue
    out.append(int(ii[j]))
    if len(out)>=120:break
print(len(ii),ii[-1]/100,len(out),flush=True)
(w/f'survey{lo}.json').write_text(json.dumps(out))
for j,i in enumerate(out):
    if j%60==0:grid=np.zeros((900,960,3),'uint8')
    cap.set(0,i*10)
    f=cv2.resize(cap.read()[1],(160,90),interpolation=cv2.INTER_AREA)
    cv2.putText(f,str(j),(0,86),0,.5,(0,255,255),2)
    y,x=j%60//6*90,j%6*160
    grid[y:y+90,x:x+160]=f
    if j%60==59 or j==len(out)-1:cv2.imwrite(str(w/f's{lo}_{j//60}.jpg'),grid)
