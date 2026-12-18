from pathlib import Path
import json,cv2,sys,numpy as np
w=Path(__file__).resolve().parent/'work/diverse'
folder=w/sys.argv[1]
panels=[]
for t in sys.argv[2:]:
    cap=cv2.VideoCapture(str(folder/'clips'/f'{t}.avi'))
    tracks=json.loads((folder/'tracks'/f'{t}.json').read_text())
    ims=[]
    for n in range(22):
        cap.grab()
        if n in [9,12,14,15,17,20]:
            im=cap.retrieve()[1]
            if n==15:
                for k,v in tracks.items():
                    if v[n]:
                        x,y,u,d=v[n][:4]
                        cv2.rectangle(im,(x,y),(u,d),(0,220,240),1)
                        cv2.putText(im,k,(x,max(y,24)),0,.8,(0,220,240),2)
            cv2.putText(im,t,(10,340),0,.8,(0,220,240),2)
            ims.append(cv2.resize(im,(368,207)))
    cap.release()
    panels.extend([np.hstack(ims[:3]),np.hstack(ims[3:])])
cv2.imwrite(str(w/'details.jpg'),np.vstack(panels))
