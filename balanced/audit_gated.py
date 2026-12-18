import cv2,numpy as np,csv,subprocess,wave
from pathlib import Path
root=Path(__file__).resolve().parents[1]
d=root/'test_video'
w=root/'balanced/work'
ff=root/'backend/tools/ffmpeg/ffmpeg.exe'
full=d/'comparison_gated.mp4'
with (d/'gated_scores.csv').open() as f:events=[e for e in csv.DictReader(f) if e['event']]
frames=set()
level=np.load(w/'dense/level.npy')
groups=[]
for e in events:
    ix=set(range(int(e['first_frame']),int(e['last_frame'])+1))
    assert not frames&ix and min(level[list(ix)])>=-30
    frames.update(ix)
    t=float(e['seconds'])
    assert round(25*t) in ix
    if not groups or t-groups[-1][-1]>.45:groups.append([])
    groups[-1].append(t)
selected=[g for g in groups if len(g)>1 and min(np.diff(g))<.199]
print('bursts',selected,flush=True)
cap=cv2.VideoCapture(str(full))
assert cap.get(7)==3941
for i in range(3941):
    ok,im=cap.read()
    assert ok
    # Outside the passing windows, both panel headers use grey "No attribution" text.
    if i not in frames:
        for x in [0,960]:
            area=im[12:62,x+300:x+760].astype('f')
            assert (np.ptp(area,axis=-1)>100).sum()<30
with wave.open(str(w/'test960/sound.wav')) as f:orig=f.readframes(f.getnframes())
assert orig==subprocess.check_output([str(ff),'-v','error','-i',str(full),'-vn','-ac','1','-ar','16000','-f','s16le','-'])
print(len(frames),'passing frames, audio exact',flush=True)
parts=[]
args=[]
length=0
for j,g in enumerate(selected):
    start=round(25*g[0])-10
    end=round(25*g[-1])+11
    length+=(end-start)*4
    args+=['-ss',str(start/25),'-t',str((end-start)/25),'-i',str(full)]
    parts.extend([f'[{j}:v]setpts=4*(PTS-STARTPTS),fps=25[v{j}]',f'[{j}:a]asetpts=PTS-STARTPTS,atempo=0.5,atempo=0.5,apad,atrim=duration={(end-start)*4/25}[a{j}]'])
parts.append(''.join(f'[v{j}][a{j}]' for j in range(len(selected)))+f'concat=n={len(selected)}:v=1:a=1[v][a]')
slow=d/'rapid_barks_quarter_speed.mp4'
subprocess.run([str(ff),'-v','error','-y',*args,'-filter_complex',';'.join(parts),'-map','[v]','-map','[a]','-c:v','libx264','-crf','18','-threads','6','-preset','veryfast','-c:a','aac','-movflags','+faststart',str(slow)],check=True)
cap=cv2.VideoCapture(str(slow))
count=int(cap.get(7))
print('slow frames',length,count)
assert abs(length-count)<=4*len(selected) and sum(cap.grab() for _ in range(count))==count
audio=np.frombuffer(subprocess.check_output([str(ff),'-v','error','-i',str(slow),'-vn','-ac','1','-ar','16000','-f','s16le','-']),'<i2')
assert audio.std()>10 and abs(len(audio)/16000-count/25)<.2
