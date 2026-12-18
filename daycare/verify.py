from pathlib import Path
import json,wave,subprocess,cv2,numpy as np
root=Path(__file__).parent.resolve()
events=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
cap=cv2.VideoCapture(str(root/'preview.mp4'))
frames={}
for e in events:
    for k,b in enumerate(e['head_xyxy']):
        frames.setdefault(e['reel_first_frame']+k,[]).append(b)
missing=[]
for n in range(int(cap.get(7))):
    ok,f=cap.read()
    assert ok
    for a,b,c,d in frames.get(n,[]):
        border=f[b:d,a:c]
        pixels=np.concatenate([border[0],border[-1],border[:,0],border[:,-1]]).astype(float)
        if ((pixels[:,2]-pixels[:,0]>70)&(pixels[:,1]>140)).mean()<.6:missing.append(n)
print('frames with boxes',len(frames),'missing',missing[:20])
with wave.open(str(root/'work/reel.wav')) as f:
    x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float)
for name in ['clean','preview']:
    stream=subprocess.check_output([str(root.parent/'backend/tools/ffmpeg/ffmpeg.exe'),'-v','error','-i',str(root/(name+'.mp4')),'-f','s16le','-ac','1','-ar','16000','-'])
    y=np.frombuffer(stream,'<i2')[:len(x)]
    print(name,'audio correlation',np.corrcoef(x,y)[0,1])
    assert np.corrcoef(x,y)[0,1]>.97
assert not missing
