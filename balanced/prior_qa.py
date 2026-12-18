from pathlib import Path
import json,cv2,numpy as np
w=Path(__file__).parent/'work'
old=w.parents[1]/'daycare'
keep=json.loads((w.parent/'prior.json').read_text())
rows=[json.loads(z) for z in (old/'events.jsonl').read_text().splitlines()]
cap=cv2.VideoCapture(str(old/'clean.mp4'))
n=-1
for j,k in enumerate(sorted(keep)):
    e=rows[k]
    if j%28==0:sheet=np.zeros((7*144,4*256,3),'uint8')
    y,x=j%28//4*144,j%4*256
    for r in range(e['reel_first_frame'],e['reel_end_frame']):
        while n<r:assert cap.grab();n+=1
        if r in [e['reel_first_frame'],e['reel_end_frame']-1]:
            yy=y+72*(r!=e['reel_first_frame'])
            f=cap.retrieve()[1]
            a,b,c,d=e['head_xyxy'][r-e['reel_first_frame']]
            cv2.rectangle(f,(a,b),(c,d),(0,255,255),4)
            sheet[yy:yy+72,x:x+128]=cv2.resize(f,(128,72),interpolation=cv2.INTER_AREA)
            sheet[yy:yy+72,x+128:x+256]=cv2.resize(f[40:256,384:],(128,72),interpolation=cv2.INTER_AREA)
    cv2.putText(sheet,str(k),(x,y+14),0,.45,(0,255,255),1)
    if j%28==27:cv2.imwrite(str(w/f'prior{j//28}.jpg'),sheet)
