from pathlib import Path
import cv2,json,numpy as np,sys,csv
p=Path(__file__).resolve().parent
w=p/'work'
d=p.parent/'test_video'
with open(d/'gated_scores.csv') as f:events={int(e['event']):e for e in csv.DictReader(f) if e['event']}
cap=cv2.VideoCapture(str(w/'test960/input.mp4'))
for key in sys.argv[1:]:
    e=events[int(key)]
    n=round(float(e['seconds'])*25)
    images=[]
    cap.set(1,n-5)
    for i in range(-5,6):
        ok,frame=cap.read()
        if i in [-5,-3,-1,0,1,3]:
            a=cv2.resize(frame,(488,275))
            cv2.putText(a,f'{(i+n)/25:.2f}',(10,22),0,.6,(0,255,255),2)
            images.append(a)
    cv2.imwrite(str(w/f'view{key}.jpg'),np.vstack([np.hstack(images[j:j+2]) for j in range(0,6,2)]))
