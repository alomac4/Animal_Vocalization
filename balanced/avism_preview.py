"""Render each AVISM sample for one second. Query indices reset each clip."""
import argparse
import csv
from pathlib import Path
import subprocess
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent / 'work/avism'
MODELS = ['R50','SwinL']
COLORS = [(70,220,255),(245,150,60),(185,80,235),(140,245,60),(60,100,255)]


def label(im,text,x,y,scale=.62):
    for color,size in [((12,12,12),4),((255,255,255),1)]:
        cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,size,cv2.LINE_AA)


def render(mode):
    dest = ROOT/mode/'full'
    with (ROOT/'timeline.csv').open() as f:
        rows = list(csv.DictReader(f))
    ffmpeg = ROOT.parents[2]/'backend/tools/ffmpeg/ffmpeg.exe'
    args = [str(ffmpeg),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x440',
            '-r','1','-i','pipe:0']
    if mode=='audio':
        args += ['-i',str(ROOT.parent/'test960/sound.wav'),'-c:a','aac']
    args += ['-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-r','10','-movflags','+faststart',str(dest/'preview.mp4')]
    prev = None
    counts = np.zeros((len(rows),2),int)
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc, (dest/'masks.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['second','clip','candidate_peaks',*MODELS])
        for t,row in enumerate(rows):
            clip = row['clip']
            if prev != clip:
                data = []
                for name in MODELS:
                    with np.load(dest/name/(clip+'.npz')) as z:
                        data.append((z['tracks'],z['masks']))
                prev = clip
            i = int(Path(row['image']).stem)
            src = cv2.imread(str(ROOT/'datasets/test/JPEGImages'/clip/row['image']))
            out = np.full((440,1280,3),(30,24,20),np.uint8)
            ids = []
            for j,(tracks,masks) in enumerate(data):
                view = cv2.resize(src,(640,360),interpolation=cv2.INTER_AREA)
                active = []
                for idx,(q,score) in enumerate(tracks):
                    mask = masks[idx,i]
                    if not mask.any():
                        continue
                    active.append(str(int(q)))
                    m = cv2.resize(mask.astype('uint8'),(640,360),interpolation=cv2.INTER_NEAREST)
                    color = COLORS[idx%len(COLORS)]
                    view[m>0] = view[m>0]*.6+np.array(color)*.4
                    contours,_ = cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(view,contours,-1,color,2)
                    if contours:
                        x,y,w,h = cv2.boundingRect(max(contours,key=cv2.contourArea))
                        label(view,f'Q{int(q)}',min(x,575),max(y,20),.54)
                counts[t,j] = len(active)
                ids.append(' '.join(active))
                out[40:400,j*640:(j+1)*640] = view
                label(out,f'AVISM  /  {MODELS[j]}     {len(active)} dog masks',j*640+12,27)
            status = 'ZERO AUDIO FEATURES' if mode=='zero_control' else 'ORIGINAL AUDIO'
            label(out,f'{t:03d}.5 s    |    {status}    |    1 fps    |    Dog masks only, bark identity unverified',12,427)
            writer.writerow([t,clip,row['peaks'],*ids])
            proc.stdin.write(out.tobytes())
        proc.stdin.close()
        assert proc.wait()==0
    print('frames with dogs', (counts>0).sum(0),'multiple', (counts>1).sum(0))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--zero-control',action='store_true')
    render('zero_control' if p.parse_args().zero_control else 'audio')
