from pathlib import Path
import cv2,sys,json,numpy as np
w=Path(__file__).parent/'work'
rows=json.loads((w/(sys.argv[1]+'.json')).read_text())
grid=[]
for idx in map(int,sys.argv[2:]):
    e=rows[idx]
    c=cv2.VideoCapture(str(w/('p%d.avi'%e['peak_cs'])))
    frames=[c.read()[1] for n in range(18)]
    a=np.hstack([cv2.resize(frames[n],(244,137),interpolation=cv2.INTER_AREA) for n in [8,11,13,16]])
    cv2.putText(a,str(idx),(0,19),0,.6,(0,255,255),2)
    grid.append(a)
cv2.imwrite(str(w/'inspect.jpg'),np.vstack(grid))
