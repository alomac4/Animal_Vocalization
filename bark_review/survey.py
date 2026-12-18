from pathlib import Path
import sys, wave, json
import numpy as np
import torch,cv2
from scipy.signal import find_peaks
sys.path.append(str(Path.cwd()))
from scripts.bark_peaks.model import load_checkpoint, predict

cache=Path(__file__).parent/'cache'
torch.set_num_threads(5)
model,_=load_checkpoint('../Animal_Vocalization_Approach2_data/bark_peaks/run_v2b/best.pt')
for name in sys.argv[1:]:
    with wave.open(str(cache/f'a{name}.wav')) as f:
        x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
    p,a=predict(model,x)
    ii=find_peaks(p,height=.53,distance=14)[0]
    print(name,len(ii),flush=True)
    np.savez(cache/f'events{name}.npz',idx=ii,peak=p,activity=a)
    cap=cv2.VideoCapture(str(cache/f'v{name}.mp4'))
    assert cap.isOpened()
    fr=-1
    for j,i in enumerate(ii):
        if j%100==0: sheet=np.zeros((10*72,10*128,3),'uint8')
        while fr<round(i*.25):
            if not cap.grab(): break
            fr+=1
        ok,f=cap.retrieve()
        if not ok: continue
        b=cv2.resize(f,(128,72),interpolation=cv2.INTER_AREA)
        cv2.putText(b,str(j),(0,70),0,.38,(0,255,255),1)
        y,u=j%100//10*72,j%10*128
        sheet[y:y+72,u:u+128]=b
        if j%100==99 or j+1==len(ii): cv2.imwrite(str(cache/f'c{name}_{j//100}.jpg'),sheet)
