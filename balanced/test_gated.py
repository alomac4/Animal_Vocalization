from pathlib import Path
import cv2,numpy as np,json,subprocess,csv,sys
p=Path(__file__).resolve().parent
w=p/'work/test960'
dest=p.parent/'test_video'
src=next(dest.glob('Dogs*.mp4'))
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
cache=w
w=p/'work/dense'
review=json.loads((w/'gate.json').read_text())
level=np.load(w/'level.npy')
passed={z['t']:z for z in review if not z['reason']}
events=[];rows=[];masks=[];moves=[]
for folder in [cache,w]:
    base=len(rows)
    rows.extend(json.loads((folder/'tiles.json').read_text()))
    with np.load(folder/'features.npz') as f:
        masks.append(f['masks'][:,0])
        moves.append(f['motion'])
    for e in json.loads((folder/'curves.json').read_text()):
        if e['peak'] not in passed:continue
        for key,(start,stop) in e['tracks'].items():e['tracks'][key]=[start+base,stop+base]
        events.append(e)
events.sort(key=lambda e:e['peak'])
assert sorted(passed)==[e['peak'] for e in events]
masks=np.concatenate(masks)
moves=np.concatenate(moves)
peaks=np.array([round(e['peak']/4) for e in events])
active={}
def pick(e,name):
    s=e[name]
    order=sorted(s,key=s.get,reverse=True)
    if len(order)<2:return ''
    a,b=order[:2]
    if s[a]<.48 or s[a]-s[b]<.18 or not e['visible'][a]:return ''
    return a
for j,e in enumerate(events):
    t=e['peak']
    passed[t]['frames']=[n for n in passed[t]['frames'] if n not in active]
    for n in passed[t]['frames']:
        assert n not in active and level[n]>=-30
        active[n]=j
    e['visible']={}
    # Limit adjacent-pulse influence. Weight the peak and its immediate surroundings.
    times=(peaks[j]+np.arange(-6,6))*4+2
    weights=np.exp(-.5*((times-t)/10)**2)
    for z in passed:
        if z!=t:weights[np.abs(times-z)<np.abs(times-t)]*=.08
    weights/=weights.sum()
    for role,(start,stop) in e['tracks'].items():
        head=moves[start+5:start+10,1:3,2]
        e['visible'][role]=bool(np.isfinite(head).any(axis=1).sum()>=3 and np.nanmax(head)>.45)
        for name in ['250','500']:
            signal=np.array([e['audio'],e['curves'][name][role]])
            cov=np.cov(signal,aweights=weights)
            e[name][role]=float(cov[0,1]/max(1e-7,np.sqrt(cov[0,0]*cov[1,1])))
assert len(set(active.values()))==len(events)
with (dest/'gated_scores.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['event','seconds','level_dbfs','above_background_db','status','first_frame','last_frame','250_match','500_match','local_scores_250','local_scores_500'])
    for z in review:
        t=z['t']
        row=[t/100,round(z['db'],1),round(z['snr'],1)]
        if z['reason']:
            writer.writerow(['',*row,z['reason'],'','','','','',''])
            continue
        j=active[round(t/4)]
        e=events[j]
        writer.writerow([j+1,*row,'candidate',min(z['frames']),max(z['frames']),pick(e,'250') or 'unknown',pick(e,'500') or 'unknown',*[json.dumps({k:round(v,3) for k,v in e[name].items()}) for name in ['250','500']]])
for name in ['250','500']:
    print(name,sum(bool(pick(e,name)) for e in events))
print('either',sum(bool(pick(e,'250') or pick(e,'500')) for e in events),flush=True)
cv2.setNumThreads(2)
colors=[(90,215,255),(226,219,76)]
white=(249,247,239);grey=(182,170,155);bg=(30,22,15)
def txt(img,s,x,y,size=.64,col=white,thick=1):
    cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_DUPLEX,size,col,thick,cv2.LINE_AA)
def stamp(n):
    return f'{n//1500:02}:{n//25%60:02}.{n%25*4:02}'
def panel(frame,n):
    im=np.full((744,1920,3),bg,'uint8')
    j=active.get(n,0)
    offset=n-peaks[j]
    e=events[j] if active.get(n)==j else None
    assert (e is not None)==(n in active)
    for side,name in enumerate(['250','500']):
        view=im[:,side*960:(side+1)*960]
        color=colors[side]
        cv2.rectangle(view,(24,18),(30,54),color,-1)
        txt(view,name+' events',48,48,.94,color,2)
        if e:
            scores=e[name]
            lead=pick(e,name)
            msg='Possible   '+lead if lead else 'Caller unknown'
            txt(view,msg,345,46,.77,color if lead else grey,2)
        else:txt(view,'No attribution',323,44,.62,grey)
        txt(view,stamp(n),782,45,.7,white)
        scene=view[72:612]
        scene[:]=frame
        if e:
            labels=[]
            for role in sorted(scores,key=lambda r:r==lead):
                best=role==lead
                idx=e['tracks'][role][0]+offset+7
                assert rows[idx][2]==n
                _,_,_,_,a,b,c,d,x,y,s=rows[idx]
                x,y,s,a,b,c,d=[round(z*1.5) for z in (x,y,s,a,b,c,d)]
                col=color if best else (244,242,238)
                if best and masks[idx].any():
                    mask=cv2.resize(np.unpackbits(masks[idx],axis=-1,count=126),(s,s),interpolation=cv2.INTER_NEAREST)
                    x0,y0=max(0,x),max(0,y)
                    x1,y1=min(960,x+s),min(540,y+s)
                    visible=mask[y0-y:y1-y,x0-x:x1-x]
                    part=scene[y0:y1,x0:x1]
                    cv2.copyTo(cv2.addWeighted(part,.74,np.full_like(part,col),.26,0),visible,part)
                    cv2.drawContours(part,cv2.findContours(visible,cv2.RETR_EXTERNAL,2)[0],-1,col,2,cv2.LINE_AA)
                for xx,h in [(a,1),(c,-1)]:
                    for yy,v in [(b,1),(d,-1)]:
                        pts=np.int32([[xx+h*14,yy],[xx,yy],[xx,yy+v*14]])
                        for cc,width in [(bg,5 if best else 3),(col,3 if best else 1)]:
                            cv2.polylines(scene,[pts],False,cc,width,cv2.LINE_AA)
                tx=max(0,min(927,(a+c)//2-16))
                ty=max(0,min(508,b-34))
                for step in range(7):
                    if all(abs(tx-u)>33 or abs(ty-v)>32 for u,v in labels):break
                    ty=ty+34 if ty<468 else max(0,b-70)
                labels.append((tx,ty))
                cv2.rectangle(scene,(tx,ty),(tx+32,ty+30),col,-1)
                txt(scene,role,tx+7,ty+23,.69,bg,2)
            txt(view,'#{:02d}'.format(j+1),22,656,.72,grey)
            for k,(role,r) in enumerate(scores.items()):
                xx=97+140*k
                cc=color if role==lead else white
                txt(view,role,xx,655,.69,cc,2)
                txt(view,f'{r:+.2f}',xx+29,655,.62,cc)
                cv2.line(view,(xx,670),(xx+111,670),(79,69,57),3)
                cv2.line(view,(xx+56,670),(xx+56+round(55*r),670),cc,4)
            if not scores:txt(view,'No stable dog track',101,655,.67,grey)
        else:
            txt(view,'No passing audio event',24,656,.66,grey)
        txt(view,f'Band level  {level[n]:.0f} dBFS',24,718,.56,grey)
        txt(view,'Local sync  /  unverified',706,718,.54,grey)
        for x in range(-25,26):
            k=n+x
            if not 0<=k<len(level):continue
            px=475+x*8
            h=int(np.clip((level[k]+55)*.64,1,35))
            cv2.line(view,(px,724),(px,724-h),color if k in active else (97,83,71),5)
            if k in peaks:cv2.circle(view,(px,682),3,white,-1)
        cv2.line(view,(475,677),(475,728),white,2)
        cv2.line(view,(0,740),(int(n*959/3941),740),color,4)
    im[:,958:962]=bg
    return im
if '--samples' in sys.argv:
    cap=cv2.VideoCapture(str(cache/'input.mp4'))
    for i,n in enumerate([16,626,630,635,1760]):
        cap.set(1,n)
        cv2.imwrite(str(w/f'check{i}.jpg'),cv2.resize(panel(cv2.resize(cap.read()[1],(960,540)),n),(960,372)))
    for n in active:assert -7<=n-peaks[active[n]]<=6
    sys.exit()
dec=subprocess.Popen([str(ff),'-v','error','-i',str(src),'-an','-vf','fps=25,scale=960:540','-pix_fmt','bgr24','-f','rawvideo','-'],stdout=subprocess.PIPE)
enc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x744','-r','25','-i','-','-i',str(src),'-map','0:v:0','-map','1:a:0','-c:a','copy','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-preset','veryfast','-threads','8','-movflags','+faststart',str(dest/'comparison_gated.mp4')],stdin=subprocess.PIPE)
n=0
while True:
    raw=dec.stdout.read(960*540*3)
    if not raw:break
    result=panel(np.frombuffer(raw,'uint8').reshape(540,960,3),n)
    enc.stdin.write(result.tobytes())
    if n%1000==0:print(n,flush=True)
    n+=1
enc.stdin.close()
assert dec.wait()==enc.wait()==0
print(n)
