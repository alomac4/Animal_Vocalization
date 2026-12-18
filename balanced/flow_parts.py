from pathlib import Path
import json,numpy as np,cv2
w=Path(__file__).parent/'work'
import sys
if '--test960' in sys.argv:
    w=w/'test960'
    sys.argv.remove('--test960')
if '--dense' in sys.argv:
    w=w/'dense'
    sys.argv.remove('--dense')
r=json.loads((w/'tiles.json').read_text())
t=np.memmap(w/'tiles.bin','uint8','r',shape=(len(r),252,252,3))
cv2.setNumThreads(1)
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
out=np.lib.format.open_memmap(w/'flow.npy','w+','int16',(len(r),2,126,126,2))
prev=None
for i,row in enumerate(r):
    gray=cv2.cvtColor(cv2.resize(t[i],(126,126),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    if i and row[:2]==r[i-1][:2]:
        for n,a,b in [(0,gray,prev),(1,prev,gray)]:
            out[i-n,n]=np.rint(dis.calc(a,b,None)*64).astype('int16')
    prev=gray
out.flush()
