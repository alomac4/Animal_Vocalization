import numpy as np,json,cv2
from pathlib import Path
w=Path(__file__).parent/'work'
d=np.load(w.parents[1]/'bark_review/cache/scores.npz')
anchors=json.loads((w.parent/'anchors.json').read_text())
out=[]
for s in [1835,2190,2790,8700,9500,10240]:
    old=np.array([i for z,i,*p in anchors if z==s])
    c=cv2.VideoCapture(str(w/f'v{s}.mp4'))
    fr=-1
    for i in d['idx']:
        if not (s+.4<i/100<s+c.get(7)/30-.4):continue
        if not 29<min(abs(old-i))<550 or d['peak'][i]<.56:continue
        n=round((i/100-s)*30)
        if n-fr>100:
            c.set(1,n)
            fr=n-1
        while fr<n:
            assert c.grab()
            fr+=1
        f=c.retrieve()[1]
        j=len(out)
        out.append([s,int(i)])
        if j%80==0:grid=np.zeros((20*69,4*256,3),'uint8')
        y,x=j%80//4*69,j%4*256
        grid[y:y+69,x:x+256]=cv2.resize(f[195:402],(256,69),interpolation=cv2.INTER_AREA)
        cv2.putText(grid,str(j),(x+218,y+64),0,.46,(0,0,0),2)
        cv2.putText(grid,str(j),(x+218,y+64),0,.46,(0,255,255),1)
        if j%80==79:cv2.imwrite(str(w/f'm{j//80}.jpg'),grid)
cv2.imwrite(str(w/f'm{j//80}.jpg'),grid)
(w/'more.json').write_text(json.dumps(out))
print(len(out))
