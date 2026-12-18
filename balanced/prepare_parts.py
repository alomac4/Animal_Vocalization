from pathlib import Path
import cv2,json,numpy as np
p=Path(__file__).parent
w=p/'work'
(p/'parts').mkdir(exist_ok=True)
events=list(map(json.loads,(p/'barks_500.jsonl').read_text().splitlines()))
cap=cv2.VideoCapture(str(p/'clean.mp4'))
cv2.setNumThreads(2)
frames={}
records=[]
crops=open(w/'tiles.bin','wb')
pos=0
for e in sorted(events,key=lambda e:e['reel_first_frame']):
    start,end=e['reel_first_frame'],e['reel_end_frame']
    lo,hi=max(start-5,e['clip_start']),min(end+5,e['clip_end'])
    while pos<hi:
        ok,im=cap.read()
        assert ok
        frames[pos]=im
        pos+=1
    for i in list(frames):
        if i<lo-60: del frames[i]
    for role,key in [('A','box_xyxy'),('B','second_xyxy')]:
        if key not in e:continue
        boxes=dict(enumerate(e[key],start))
        assert len(boxes)==end-start
        for seq,d in [(range(start-1,lo-1,-1),-1),(range(end,hi),1)]:
            for i in seq:
                a,b,c,f=boxes[i-d]
                x,y=max(0,a-14),max(0,b-14)
                m=cv2.matchTemplate(frames[i][y:f+14,x:c+14],frames[i-d][b:f,a:c],cv2.TM_CCOEFF_NORMED)
                _,score,_,(u,v)=cv2.minMaxLoc(m)
                boxes[i]=[x+u,y+v,x+u+c-a,y+v+f-b] if score>.55 else boxes[i-d]
        for i in range(lo,hi):
            a,b,c,f=boxes[i]
            s=round(1.24*max(c-a,f-b))
            x,y=(a+c-s)//2,(b+f-s)//2
            tile=cv2.warpAffine(frames[i],np.float32([[1,0,-x],[0,1,-y]])*252/s,(252,252))
            crops.write(tile.tobytes())
            records.append([e['id'],role,i,int(i>=end)-int(i<start),a,b,c,f,x,y,s])
crops.close()
(w/'tiles.json').write_text(json.dumps(records))
print(len(records))
