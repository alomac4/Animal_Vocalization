from pathlib import Path
import cv2,json,numpy as np
w=Path(__file__).parent/'work'
ims=[cv2.imread(str(w/f'z{n}.jpg')) for n in range(35)]
order=json.loads((w.parent/'neighbors.json').read_text())
for n,j in enumerate(order):
    if n%60==0:a=np.zeros((10*111,6*135,3),'uint8')
    y,x=j%48//6*144,j%6*172
    u,v=n%60//6*111,n%6*135
    tile=cv2.resize(ims[j//48][y:y+144,x:x+172],(135,111))
    cv2.rectangle(tile,(0,0),(35,14),0,-1)
    cv2.putText(tile,str(n),(0,12),0,.44,(0,255,255),1)
    a[u:u+111,v:v+135]=tile
    if n%60==59 or n==len(order)-1:cv2.imwrite(str(w/f'n{n//60}.jpg'),a)
