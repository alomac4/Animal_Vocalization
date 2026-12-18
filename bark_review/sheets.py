import cv2, numpy as np, sys
from pathlib import Path
cache=Path(__file__).parent/'cache'
start,end=map(int,sys.argv[1:3])
d=np.load(cache/'scores.npz')
p=d['peak']
ii=d['idx']
ii=ii[(ii>=100*start)&(ii<100*end)&(p[ii]>=float(sys.argv[3]))]
cap=cv2.VideoCapture(str(cache/f'v{start}.mp4'))
assert cap.isOpened()
print(len(ii),flush=True)
np.save(cache/f'i{start}.npy',ii)
fr=-1
for j,i in enumerate(ii):
    if j%60==0: sheet=np.zeros((10*90,6*160,3),'uint8')
    target=round((i-100*start)*.3)
    while fr<target:
        assert cap.grab()
        fr+=1
    ok,f=cap.retrieve()
    a=cv2.resize(f,(160,90),interpolation=cv2.INTER_AREA)
    cv2.putText(a,str(j),(0,88),0,.4,(0,255,255),1)
    y,x=j%60//6*90,j%6*160
    sheet[y:y+90,x:x+160]=a
    if j%60==59 or j+1==len(ii): cv2.imwrite(str(cache/f's{start}_{j//60}.jpg'),sheet)
