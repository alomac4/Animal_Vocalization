from pathlib import Path
import cv2,json,numpy as np,sys,concurrent.futures as cf
w=Path(__file__).resolve().parent/'work/diverse'
files=json.loads((w/'sources.json').read_text(encoding='utf-8-sig'))
cv2.setNumThreads(1)
def overview(i):
    c=cv2.VideoCapture(files[i],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    ims=[]
    for t in np.linspace(.02,.98,12):
        c.set(1,round(c.get(7)*t))
        f=cv2.resize(c.read()[1],(224,126))
        cv2.putText(f,str(i),(6,20),0,.65,(0,255,255),2)
        ims.append(f)
    c.release()
    return np.vstack([np.hstack(ims[j:j+6]) for j in [0,6]])

if __name__=='__main__':
    with cf.ThreadPoolExecutor(4) as pool:
        cv2.imwrite(str(w/'long.jpg'),np.vstack(list(pool.map(overview,[1,2,9,10]))))
