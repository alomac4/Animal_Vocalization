import cv2,numpy as np,json,csv
from pathlib import Path
p=Path(__file__).resolve().parent
d=p.parent/'test_video'
w=p/'work/test960'
with open(d/'track_audit.csv') as f:tracks={e['key']:e for e in csv.DictReader(f)}
with np.load(w/'features.npz') as f:masks=f['masks']
tiles=np.memmap(w/'tiles.bin','uint8','r',shape=(len(masks),252,252,3))
events={e['peak']:e for e in json.loads((w/'events.json').read_text())}
canvas=np.full((1120,1200,3),(31,25,21),'uint8')
def say(t,x,y,sz=.63,col=(249,244,238)):
    cv2.putText(canvas,t,(x,y),cv2.FONT_HERSHEY_DUPLEX,sz,col,1,cv2.LINE_AA)
say('What the two models saw',24,39,.94)
say('White = outline    /    Green = estimated head    /    Orange = muzzle    /    Scores measure audio sync',24,75,.59)
for j,key in enumerate(['4B','20C','54B','54C']):
    tr=tracks[key]
    start=events[round(float(tr['t'])*100)]['tracks'][tr['role']][0]
    y=115+j*250
    say(f"{float(tr['t']):.2f} s    /    Dog {tr['role']}     |     250   {float(tr['sync250']):+.2f}     |     500   {float(tr['sync500']):+.2f}     |     Muzzle mask   {tr['muzzle_frames']}/5",24,y,.67)
    for k,i in enumerate(range(start+5,start+10)):
        x=24+k*232
        frame=tiles[i].copy()
        for m,c in zip(masks[i],[(245,245,245),(100,245,90),(0,130,255)]):
            mask=cv2.resize(np.unpackbits(m,axis=-1,count=126),(252,252),interpolation=cv2.INTER_NEAREST)
            cv2.drawContours(frame,cv2.findContours(mask,cv2.RETR_EXTERNAL,2)[0],-1,c,2,cv2.LINE_AA)
        canvas[y+12:y+218,x:x+206]=cv2.resize(frame,(206,206),interpolation=cv2.INTER_AREA)
cv2.imwrite(str(d/'diagnostic.jpg'),canvas)
