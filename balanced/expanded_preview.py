from pathlib import Path
import cv2,subprocess,json,csv,numpy as np,wave
p=Path(__file__).resolve().parent
w=p/'work';d=p/'expanded';v=w/'expand'
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
with (d/'external_tracks.csv').open() as f:decisions={(round(float(r['seconds'])*100),r['track']):r for r in csv.DictReader(f)}
gate={e['t']:e for e in json.loads((w/'dense/gate.json').read_text()) if not e['reason']}
data={}
for sub in ['test960','dense']:
    base=w/sub
    rows=json.loads((base/'tiles.json').read_text())
    for e in json.loads((base/'events.json').read_text()):
        if e['peak'] in gate:data[e['peak']]={r:rows[a:b] for r,(a,b) in e['tracks'].items()}
windows={}
for j,t in enumerate(sorted(gate)):
    for n in gate[t]['frames']:windows.setdefault(n,(j+1,t))
assert len(windows)==329 and len(set(windows.values()))==65
# Keep nearby calls together at half playback speed.
clips=[]
for n in sorted(windows):
    if not clips or n-10>clips[-1][1]:clips.append([n-10,n+11])
    else:clips[-1][1]=n+11
with wave.open(str(w/'test960/sound.wav')) as f, wave.open(str(v/'samples.wav'),'wb') as out:
    out.setparams(f.getparams())
    for a,b in clips:f.setpos(a*640);out.writeframes(f.readframes((b-a)*640))
target=d/'comparison.mp4'
proc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-s','1920x516','-r','25','-pix_fmt','bgr24','-i','-','-i',str(v/'samples.wav'),'-af','atempo=0.5,apad','-shortest','-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-threads','6','-crf','17','-c:a','aac','-movflags','+faststart',str(target)],stdin=subprocess.PIPE)
cap=cv2.VideoCapture(str(w/'test960/input.mp4'))
colors=[(80,213,255),(237,216,72),(164,236,122)]
bg=(33,24,17);white=(246,242,232)
def label(im,s,x,y,scale=.57,c=white,bold=1):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_DUPLEX,scale,c,bold,cv2.LINE_AA)
count=0
for a,b in clips:
    cap.set(1,a)
    for n in range(a,b):
        ok,frame=cap.read()
        assert ok
        out=np.full((516,1920,3),bg,np.uint8)
        for side,size in enumerate(['250','500','1500']):
            panel=out[:,640*side:640*(side+1)]
            scene=panel[58:418]
            scene[:]=frame
            col=colors[side]
            label(panel,size+' events',14,38,.81,col,2)
            label(panel,f'{n/25:.2f} s',519,37,.64)
            if n in windows:
                j,t=windows[n];matches=[]
                for l,(role,track) in enumerate(data[t].items()):
                    r=decisions[t,role]
                    on=r['candidate_'+size]=='possible'
                    if on:matches.append(role)
                    x,y,u,z=track[7+n-round(t/4)][4:8]
                    c=col if on else white
                    cv2.rectangle(scene,(x,y),(u,z),bg,4 if on else 2)
                    cv2.rectangle(scene,(x,y),(u,z),c,3 if on else 1)
                    tx=min(616,x);ty=max(0,y-24)
                    cv2.rectangle(scene,(tx,ty),(tx+22,ty+23),c,-1)
                    label(scene,role,tx+4,ty+18,.56,bg,2)
                    label(panel,role+' %+.2f'%float(r['score_'+size]),13+l*104,453,.52,c,2 if on else 1)
                label(panel,'Possible  '+' + '.join(matches) if matches else 'Caller unknown',217,37,.64,col if matches else white)
                label(panel,f'#{j:02}    /    Audio sync scores    /    Unverified',14,495,.54)
            else:
                label(panel,'Context',223,37,.59)
                label(panel,'Half speed    /    Same audio and tracks across models',14,459,.56)
        out[:,639:642]=bg;out[:,1279:1282]=bg
        proc.stdin.write(out.tobytes()*2);count+=2
proc.stdin.close();assert proc.wait()==0
cap=cv2.VideoCapture(str(target))
assert cap.get(7)==count and sum(cap.grab() for _ in range(count))==count
print('frames',count,'duration',count/25)
