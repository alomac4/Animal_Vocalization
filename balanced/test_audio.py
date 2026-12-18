from pathlib import Path
import sys,torch,subprocess,numpy as np,wave,json
from scipy.signal import find_peaks
p=Path(__file__).resolve().parent
w=p/'work/test960'
w.mkdir(exist_ok=True)
src=next((p.parent/'test_video').glob('Dogs*.mp4'))
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
sys.path.append(str(p.parent))
from scripts.bark_peaks.model import load_checkpoint,predict
torch.set_num_threads(4)
net,_=load_checkpoint(p.parent.parent/'Animal_Vocalization_Approach2_data/bark_peaks/run_v2b/best.pt')
subprocess.run([str(ff),'-v','error','-y','-i',str(src),'-map','0:a:0','-ac','1','-ar','16000',str(w/'sound.wav')],check=True)
with wave.open(str(w/'sound.wav')) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
a,b=predict(net,x)
peaks=find_peaks(a,height=.45,distance=20)[0]
print(len(peaks),peaks[:30],np.percentile(a[peaks],[10,50,90]))
(w/'peaks.json').write_text(json.dumps([[int(i),float(a[i])] for i in peaks if 35<i<len(a)-40]))
np.save(w/'activity.npy',b)
