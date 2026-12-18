from pathlib import Path
import subprocess,sys,torch,numpy as np
from scipy.signal import find_peaks
root=Path(__file__).resolve().parent.parent
sys.path.append(str(root))
from scripts.bark_peaks.model import load_checkpoint,predict
w=root/'balanced/work'
w.mkdir(exist_ok=True)
src=Path.home()/'Downloads/Dogs Playing for 7 Hours.mp4'
torch.set_num_threads(5)
model,_=load_checkpoint(root.parent/'Animal_Vocalization_Approach2_data/bark_peaks/run_v2b/best.pt')
proc=subprocess.Popen([str(root/'backend/tools/ffmpeg/ffmpeg.exe'),'-v','error','-i',str(src),'-vn','-ac','1','-ar','16000','-f','s16le','-'],stdout=subprocess.PIPE)
peaks=[]
with (w/'play.raw').open('wb') as out:
    for j in range(100):
        raw=proc.stdout.read(300*32000)
        if not raw:break
        out.write(raw)
        out.flush()
        x=np.frombuffer(raw,'<i2').astype('f')/32768
        p,a=predict(model,x)
        ii=find_peaks(p,height=.45,distance=25)[0]
        for i in ii:
            if i<50 or i>len(p)-50:continue
            e=np.sqrt(np.mean(x[(i-40)*160:(i+40)*160].reshape(80,160)**2,1))
            q=p[i]*a[i]**.35*max(e[34:49])**.3*(max(e[34:49])/(.001+np.percentile(e,20)))**.25
            peaks.append([j*30000+i,p[i],a[i],q])
        np.save(w/'scores.npy',peaks)
        if j%10==0:print(j,len(peaks),flush=True)
assert proc.wait()==0
