from pathlib import Path
import cv2, numpy as np, sys
cache=Path(__file__).parent/'cache'
name=sys.argv[1]
ii=np.load(cache/f'events{name}.npz')['idx']
cap=cv2.VideoCapture(str(cache/f'v{name}.mp4'))
frames={}
fr=-1
for j,i in enumerate(ii):
    if j%40==0: sheet=np.zeros((10*78,4*336,3),'uint8')
    t=int(round(i/4))
    while fr<t+3:
        ok,f=cap.read()
        if not ok: break
        fr+=1
        frames[fr]=cv2.resize(f,(110,62),interpolation=cv2.INTER_AREA)
        frames.pop(fr-8,None)
    row=np.hstack([frames.get(t+k,frames[fr]) for k in (-3,0,3)])
    y,x=j%40//4*78,j%4*336
    sheet[y:y+62,x:x+330]=row
    cv2.putText(sheet,str(j),(x+145,y+75),0,.45,(0,255,255),1)
    if j%40==39 or j==len(ii)-1: cv2.imwrite(str(cache/f'm{name}_{j//40}.jpg'),sheet)
