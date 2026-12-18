"""Create a local preview with the original audio and a short silent freeze at each target."""
from pathlib import Path
import subprocess, json, cv2, numpy as np, wave
root=Path(__file__).parent
cache=root/'cache'
ff=root.parent/'backend/tools/ffmpeg/ffmpeg.exe'
rows=[json.loads(s) for s in (root/'barks_500.jsonl').read_text().splitlines()]
rows+= [json.loads((root/'barks_unknown.jsonl').read_text().splitlines()[0])]
out=cv2.VideoWriter(str(cache/'reel.avi'),cv2.VideoWriter_fourcc(*'MJPG'),30,(960,648))
assert out.isOpened()
with wave.open(str(cache/'reel.wav'),'wb') as wav:
    wav.setparams((1,2,24000,0,'NONE',''))
    for dog in ['bib','swimmer','gray','pairWhite','blue','window','white','porch','fence','rug','unknown']:
        j,r=next((j,r) for j,r in enumerate(rows) if (r['markers'] or [{'dog_id':'unknown'}])[0]['dog_id']==dog and r['preview_s']>1)
        path=cache/(r['source']+'.mp4')
        t=r['preview_s']
        cmd=[str(ff),'-nostdin','-v','error','-ss',str(t-1),'-i',str(path),'-t','1.8']
        raw=subprocess.check_output(cmd+['-an','-vf','fps=30,scale=960:540','-pix_fmt','bgr24','-f','rawvideo','-'])
        snd=subprocess.check_output(cmd+['-vn','-ac','1','-ar','24000','-f','s16le','-'])
        frames=np.frombuffer(raw,'uint8').reshape(-1,540,960,3)
        wav.writeframes(snd[:86400].ljust(86400,b'\0')+bytes(57600))
        for n in range(90):
            frame=np.full((648,960,3),(29,25,16),'uint8')
            frame[:540]=frames[min(len(frames)-1,n if n<54 else 30)]
            if abs(n-30)<=3 or n>=54:
                for h,m in enumerate(r['markers']):
                    pos=(round(960*m['x']),round(540*m['y']))
                    cv2.circle(frame,pos,40,[(87,224,255),(255,239,105)][h],3,cv2.LINE_AA)
            title='  +  '.join(m['description'] for m in r['markers']) or 'Unknown source'
            if r['overlap']=='possible': title='Possible overlap   /   Black dog with white bib + white dog'
            cv2.putText(frame,title,(24,584),0,.77,(240,245,242),2,cv2.LINE_AA)
            mode='PEAK FRAME' if n>=54 else 'REPLAY'
            cv2.putText(frame,f'#{j+1}    {mode}    /    {r["source"]}    {r["peak_s"]:.2f} s    /    AI proposal',(24,623),0,.65,(193,230,117),1,cv2.LINE_AA)
            out.write(frame)
out.release()
subprocess.run([str(ff),'-nostdin','-v','error','-i',str(cache/'reel.avi'),'-i',str(cache/'reel.wav'),'-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(cache/'sample.mp4')],check=True)
