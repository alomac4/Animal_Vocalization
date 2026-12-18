from pathlib import Path
import numpy as np,cv2,json
w=Path(__file__).parent/'work'
root=w.parents[1]/'daycare'
rows=[json.loads(r) for r in (root/'events.jsonl').read_text().splitlines()]
cap=cv2.VideoCapture(str(root/'clean.mp4'))
frames={e['reel_first_frame']+len(e['head_xyxy'])//2:e for e in rows}
j=0
for n in range(int(cap.get(7))):
    assert cap.grab()
    if n not in frames:continue
    e=frames[n]
    if j%80==0:sheet=np.zeros((900,1280,3),'uint8')
    f=cap.retrieve()[1]
    a,b,c,d=e['head_xyxy'][len(e['head_xyxy'])//2]
    cv2.rectangle(f,(a,b),(c,d),(0,255,255),5)
    tile=cv2.resize(f,(160,90),interpolation=cv2.INTER_AREA)
    cv2.putText(tile,str(j),(0,14),0,.48,(0,255,255),1)
    y,x=j%80//8*90,j%8*160
    sheet[y:y+90,x:x+160]=tile
    if j%80==79 or j==249:cv2.imwrite(str(w/f'd{j//80}.jpg'),sheet)
    j+=1
