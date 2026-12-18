import numpy as np,cv2,json,concurrent.futures as cf,sys
from pathlib import Path
w=Path(__file__).parent/'work'
src=Path.home()/'Downloads/Dogs Playing for 7 Hours.mp4'
cv2.setNumThreads(1)
ii=json.loads((w/'rank.json').read_text())
def extract(part):
    cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,4])
    fr=-1
    for i in sorted(part):
        file=w/f'p{i}.avi'
        if file.exists():continue
        t=round(i*.25)
        ns=np.round(np.arange(t-12,t+13)*2400/1001).astype(int)
        if fr>=ns[0] or ns[0]-fr>180:
            cap.set(1,int(ns[0]))
            fr=ns[0]-1
        out=cv2.VideoWriter(str(w/f'tmp{i}.avi'),cv2.VideoWriter_fourcc(*'MJPG'),25,(640,360))
        assert out.isOpened()
        for n in ns:
            while fr<n:
                assert cap.grab()
                fr+=1
            out.write(cv2.resize(cap.retrieve()[1],(640,360),interpolation=cv2.INTER_AREA))
        out.release()
        (w/f'tmp{i}.avi').rename(file)
lo,hi=map(int,sys.argv[1:])
with cf.ThreadPoolExecutor(4) as pool:
    for j in range(lo,hi,400):
        arr=sorted(ii[j:min(j+400,hi)])
        list(pool.map(extract,np.array_split(arr,4)))
        print(j,flush=True)
