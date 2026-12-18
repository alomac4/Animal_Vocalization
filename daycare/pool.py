import cv2,numpy as np,sys
from pathlib import Path
work=Path(__file__).parent/'work'
d=np.load(work.parents[1]/'bark_review/cache/scores.npz')
idx=d['idx']
for key in sys.argv[1:]:
    s=int(key)
    c=cv2.VideoCapture(str(work/f'v{s}.mp4'))
    assert c.isOpened()
    end=s+c.get(7)/30
    ii=idx[(idx>(s+.2)*100)&(idx<(end-.2)*100)&(d['peak'][idx]>.58)]
    # shortlist regular trains of barks
    good=[]
    for i in ii:
        score=sum(np.any(abs(ii-i-n*55)<12) for n in [-2,-1,1,2])
        if score>=2 or d['peak'][i]>.86:good.append(i)
    ii=np.array(good)
    np.save(work/f'i{s}.npy',ii)
    print(s,len(ii),flush=True)
    fr=-1
    for j,i in enumerate(ii):
        if j%100==0: grid=np.zeros((10*78,10*145,3),'uint8')
        while fr<round((i/100-s)*30):
            assert c.grab()
            fr+=1
        f=c.retrieve()[1]
        b=cv2.resize(f[100:399],(145,57),interpolation=cv2.INTER_AREA)
        y,x=j%100//10*78,j%10*145
        grid[y:y+57,x:x+145]=b
        cv2.putText(grid,str(j),(x+3,y+71),0,.4,(0,255,255),1)
        if j%100==99 or j+1==len(ii):cv2.imwrite(str(work/f'p{s}_{j//100}.jpg'),grid)
