"""Generate aligned audio/video and a compact inspection reel for the proposed callers."""
from pathlib import Path
import wave,subprocess,json,cv2,numpy as np,sys
P=Path(__file__).resolve().parent
D=P/'diverse'
W=P/'work/diverse'
ffmpeg=str(P.parent/'backend/tools/ffmpeg/ffmpeg.exe')
ffprobe=str(P.parent/'backend/tools/ffmpeg/ffprobe.exe')
events=[json.loads(line) for line in (D/'events.jsonl').read_text(encoding='utf8').splitlines()]
audio={i:np.memmap(W/str(i)/'audio.raw','<i2','r') for i in set(e['video'] for e in events)}
cv2.setNumThreads(1)

def sound(events,path):
    with wave.open(str(path),'wb') as wav:
        wav.setparams((1,2,16000,0,'NONE',''))
        for e in events:
            a=audio[e['video']]
            l=(e['peak']-60)*160
            h=l+31*640
            x=np.pad(a[max(0,l):h],(max(0,-l),max(0,h-len(a)))).astype(float)
            assert len(x)==31*640
            x[:80]*=np.linspace(0,1,80)
            x[-80:]*=np.linspace(1,0,80)
            wav.writeframes(x.astype('<i2').tobytes())

def verify(path,n):
    check=subprocess.check_output([ffprobe,'-v','error','-show_entries','stream=codec_name,nb_frames,duration','-of','json',str(path)])
    print(path.name,check.decode(),flush=True)
    v,a=json.loads(check)['streams']
    assert int(v['nb_frames'])==31*n and abs(float(a['duration'])-31*n/25)<.05

def source(events):
    items=W/'reel.txt'
    items.write_text(''.join("file '%s/clips/%s.avi'\nduration 1.240000\n"%(e['video'],e['peak']) for e in events))
    sound(events,W/'reel.wav')
    base=[ffmpeg,'-v','error','-y','-nostdin','-f','concat','-safe','1','-i',str(items),'-i',str(W/'reel.wav')]
    tail=['-pix_fmt','yuv420p','-g','31','-r','25','-c:a','aac','-b:a','80k','-movflags','+faststart',str(D/'clips.mp4')]
    try:
        subprocess.run(base+['-c:v','h264_nvenc','-preset','p2','-cq','20']+tail,check=True)
    except subprocess.CalledProcessError:
        subprocess.run(base+['-c:v','libx264','-preset','veryfast','-crf','19','-threads','8']+tail,check=True)
    verify(D/'clips.mp4',len(events))

def overlay(events):
    sound(events,W/'preview.wav')
    args=[ffmpeg,'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x440','-r','25','-i','pipe:0',
          '-i',str(W/'preview.wav'),'-c:v','libx264','-threads','5','-crf','17','-preset','veryfast',
          '-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(D/'preview.mp4')]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for e in events:
            folder=W/str(e['video'])
            t=e['peak']
            tracks=json.loads((folder/'tracks'/f'{t}.json').read_text())
            cap=cv2.VideoCapture(str(folder/'clips'/f'{t}.avi'))
            calls=','.join(e['callers'])
            for n in range(31):
                ok,im=cap.read()
                assert ok
                cs=t+4*(n-15)
                active=cs<e['end'] and cs+4>e['start']
                bar=np.full((440,640,3),(32,25,18),'uint8')
                for k,v in sorted(tracks.items(),key=lambda item:item[0] in e['callers']):
                    if not v[n]:continue
                    x,y,r,d,_=v[n]
                    pos=active and k in e['callers']
                    neg=active and k in e['silent']
                    col=(40,205,255) if pos else (240,226,65) if neg else (185,185,185)
                    cv2.rectangle(im,(x,y),(r,d),col,3 if pos else 1)
                    cv2.putText(im,k,(x,max(16,y)),0,.56,(0,0,0),3)
                    cv2.putText(im,k,(x,max(16,y)),0,.56,col,1,cv2.LINE_AA)
                bar[38:398]=im
                cv2.putText(bar,f"{e['id']}   |   {t/100:.2f}s   |   Proposed caller {calls}",(12,24),0,.61,(235,235,235),1,cv2.LINE_AA)
                cv2.putText(bar,'Gold: proposed caller     Cyan: likely silent     Gray: unknown',(12,431),0,.52,(230,230,230),1,cv2.LINE_AA)
                cv2.rectangle(bar,((e['start']-t+60)*5,401),((e['end']-t+60)*5,406),(40,205,255),-1)
                cv2.line(bar,(n*20,399),(n*20,409),(255,255,255),3)
                proc.stdin.write(bar.tobytes())
            cap.release()
        proc.stdin.close()
        assert proc.wait()==0
    verify(D/'preview.mp4',len(events))
    (D/'preview_index.json').write_text(json.dumps({e['id']:round(j*1.24,2) for j,e in enumerate(events)},indent=2))

if __name__=='__main__':
    if '--test' in sys.argv:
        source(events[:5])
    else:
        overlay([e for e in events if e['status']=='visual'])
        if '--preview-only' not in sys.argv:source(events)


