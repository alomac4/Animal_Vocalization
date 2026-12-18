import cv2,json,subprocess,numpy as np,csv,wave
from pathlib import Path
p=Path(__file__).resolve().parent
w=p/'work/test960'
dest=p.parent/'test_video'
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
full=dest/'comparison_250_vs_500.mp4'
short=dest/'disagreements_slow.mp4'
with open(dest/'alignment.csv') as f:
    disagree=[r for r in csv.DictReader(f) if r['dog_id']=='A' and r['highlight_250'] and r['highlight_500'] and r['highlight_250']!=r['highlight_500']]
peaks=[round(float(row['peak_seconds'])*25) for row in disagree]
filters=[]
for i,n in enumerate(peaks):
    start=(n-15)/25
    filters.append(f'[0:a]atrim=start={start}:duration=1.2,asetpts=PTS-STARTPTS,atempo=0.5,apad,atrim=duration=3.4[a{i}]')
filters.append(''.join(f'[a{i}]' for i in range(len(peaks)))+f'concat=n={len(peaks)}:v=0:a=1[all]')
proc=subprocess.Popen([str(ff),'-v','error','-y','-i',str(full),'-f','rawvideo','-pix_fmt','bgr24','-s','1920x808','-r','25','-i','-','-filter_complex',';'.join(filters),'-map','1:v','-map','[all]','-c:v','libx264','-crf','17','-preset','veryfast','-threads','6','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart',str(short)],stdin=subprocess.PIPE)
cap=cv2.VideoCapture(str(full))
assert cap.get(5)==25 and int(cap.get(7))==3941
seen=0
for n in range(3941):
    ok,frame=cap.read()
    assert ok
    for j,peak in enumerate(peaks):
        if not peak-15<=n<peak+15:continue
        if n==peak:
            still=frame.copy()
            if j==1:cv2.imwrite(str(dest/'comparison.jpg'),still)
        for frozen in ([False,True] if n==peak+14 else [False]):
            result=np.full((808,1920,3),(48,36,23),np.uint8)
            result[64:]=still if frozen else frame
            text=f'Disagreement   {j+1} / {len(peaks)}      |      Window {disagree[j]["window"]}      |      '+('Peak frame   /   paused' if frozen else 'Half speed')
            cv2.putText(result,text,(25,43),cv2.FONT_HERSHEY_DUPLEX,.9,(250,245,232),1,cv2.LINE_AA)
            proc.stdin.write(result.tobytes()*(25 if frozen else 2))
            seen+=25 if frozen else 2
proc.stdin.close()
assert proc.wait()==0
cap=cv2.VideoCapture(str(short))
assert cap.get(7)==seen and sum(cap.grab() for _ in range(seen))==seen
def samples(path):
    return np.frombuffer(subprocess.check_output([str(ff),'-v','error','-i',str(path),'-vn','-ac','1','-ar','16000','-f','s16le','-']),'<i2')
with wave.open(str(w/'sound.wav')) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
y=samples(full)
z=samples(short)
assert abs(len(z)/16000-seen/25)<.1 and z.std()>10
assert np.array_equal(x,y)
print('Decoded both videos. Audio verified.',len(y)/16000,seen/25)
