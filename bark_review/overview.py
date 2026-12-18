import cv2, sys, numpy as np
from pathlib import Path
src, = (Path.home()/'Downloads').glob('*Doggy Daycare*.mp4')
cache = Path(__file__).parent / 'cache'
cap = cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,4])
d = np.load(cache/'scores.npz')
idx,p = d['idx'], d['peak']
for page in range(4):
    sheet=np.zeros((14*72,8*128,3),'uint8')
    for j in range(112):
        t=(page*112+j)*30
        ii=idx[(idx>=100*t)&(idx<100*(t+30))]
        if len(ii)<5: continue
        cap.set(1,round(ii[p[ii].argmax()]*.3))
        ok,f=cap.read()
        if not ok: continue
        a=cv2.resize(f,(128,72))
        cv2.putText(a,str(t),(0,70),0,.4,(0,255,255),1)
        y,x=j//8*72,j%8*128
        sheet[y:y+72,x:x+128]=a
    cv2.imwrite(str(cache/f'o{page}.jpg'),sheet)
    print(page,flush=True)
