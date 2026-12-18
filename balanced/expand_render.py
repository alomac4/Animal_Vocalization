from pathlib import Path
import cv2,json,wave,numpy as np,subprocess
p=Path(__file__).resolve().parent
w=p/'work';v=w/'expand';d=p/'expanded'
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
rows=list(map(json.loads,(d/'barks_1500.jsonl').read_text().splitlines()))
assert len(rows)==1500
src=np.memmap(w/'play.raw','<i2','r')
cv2.setNumThreads(1)
with wave.open(str(w/'sound.wav')) as f, wave.open(str(v/'reel.wav'),'wb') as out:
    out.setparams(f.getparams())
    out.writeframes(f.readframes(f.getnframes()))
    for e in rows[500:]:
        start=(round(e['peak_cs']/4)-12)*640
        out.writeframes(src[start:start+16000].tobytes())
proc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x360','-r','25','-i','-','-i',str(v/'reel.wav'),'-c:v','libx264','-threads','7','-preset','veryfast','-g','25','-crf','17','-pix_fmt','yuv420p','-c:a','aac','-b:a','112k','-movflags','+faststart',str(d/'clean.mp4')],stdin=subprocess.PIPE)
for i in range(1001):
    cap=cv2.VideoCapture(str(p/'clean.mp4' if i==0 else w/('p%d.avi'%rows[499+i]['peak_cs'])))
    for k in range(9670 if i==0 else 25):
        ok,im=cap.read()
        assert ok
        proc.stdin.write(im.tobytes())
    cap.release()
    if i%100==0:print(i,flush=True)
proc.stdin.close()
assert proc.wait()==0
