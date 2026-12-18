from pathlib import Path
import cv2,numpy as np,json,subprocess,csv,sys
p=Path(__file__).resolve().parent
w=p/'work/test960'
dest=p.parent/'test_video'
src=next(dest.glob('Dogs*.mp4'))
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
events=json.loads((w/'predictions.json').read_text())
rows=json.loads((w/'tiles.json').read_text())
with np.load(w/'features.npz') as f:masks=f['masks'][:,0]
cv2.setNumThreads(2)
colors=[(90,215,255),(226,219,76)]
white=(249,247,239);grey=(182,170,155);bg=(30,22,15)
def txt(img,s,x,y,size=.64,col=white,thick=1):
    cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_DUPLEX,size,col,thick,cv2.LINE_AA)
def pick(scores):
    order=sorted(scores,key=scores.get,reverse=True)
    if len(order)<2:return ''
    a,b=order[:2]
    return a if scores[a]>=.30 and scores[a]-scores[b]>=.12 else ''
def stamp(n):
    return f'{n//1500:02}:{n//25%60:02}.{n%25*4:02}'
with (dest/'alignment.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['window','peak_seconds','dog_id','sync_250','sync_500','highlight_250','highlight_500'])
    for e in events:
        for role in list(e['tracks']) or ['']:
            writer.writerow([e['id'],e['peak']/100,role,e['250'].get(role,''),e['500'].get(role,''),pick(e['250']),pick(e['500'])])
multi=[e for e in events if len(e['tracks'])>=2]
diff=[e for e in multi if pick(e['250']) and pick(e['500']) and pick(e['250'])!=pick(e['500'])]
same=[e for e in multi if pick(e['250']) and pick(e['250'])==pick(e['500'])]
print('different',len(diff),'same',len(same),'one or both unclear',len(multi)-len(diff)-len(same),flush=True)
peaks=np.array([round(e['peak']/4) for e in events])
def panel(frame,n):
    im=np.full((744,1920,3),bg,'uint8')
    j=int(np.argmin(abs(peaks-n)))
    offset=n-peaks[j]
    e=events[j] if -7<=offset<=6 else None
    for side,name in enumerate(['250','500']):
        view=im[:,side*960:(side+1)*960]
        color=colors[side]
        cv2.rectangle(view,(24,18),(30,54),color,-1)
        txt(view,name+' events',48,48,.94,color,2)
        if e:
            scores=e[name]
            lead=pick(scores)
            msg='Best sync   '+lead if lead else ('Unclear' if len(scores)>1 else 'One track' if scores else 'No track')
            txt(view,msg,345,46,.77,color if lead else grey,2)
        else:txt(view,'Between sound windows',323,44,.62,grey)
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
                active=role==lead
                cc=color if active else white
                txt(view,role,xx,655,.69,cc,2)
                txt(view,f'{r:+.2f}',xx+29,655,.62,cc)
                cv2.line(view,(xx,670),(xx+111,670),(79,69,57),3)
                cv2.line(view,(xx+56,670),(xx+56+round(55*r),670),cc,4)
            if not scores:txt(view,'No stable dog track',101,655,.67,grey)
        else:
            txt(view,'Waiting for a possible bark',24,656,.66,grey)
        txt(view,'Audio-motion correlation   /   -1 to +1    •    Highlight = stronger match, caller unverified'.replace('•','|'),24,710,.57,grey)
        cv2.line(view,(0,740),(int(n*959/3941),740),color,4)
    im[:,958:962]=bg
    return im
if '--samples' in sys.argv:
    cap=cv2.VideoCapture(str(w/'input.mp4'))
    for name,seq in [('difference',diff),('agreement',same),('crowd',[e for e in events if len(e['tracks'])>=5])]:
        if not seq:continue
        event=min(seq,key=lambda e:abs(len(e['tracks'])-3))
        n=round(event['peak']/4)
        print(name,n/25)
        cap.set(1,n)
        cv2.imwrite(str(w/(name+'.jpg')),cv2.resize(panel(cv2.resize(cap.read()[1],(960,540)),n),(1280,496),interpolation=cv2.INTER_AREA))
    sys.exit()
dec=subprocess.Popen([str(ff),'-v','error','-i',str(src),'-an','-vf','fps=25,scale=960:540','-pix_fmt','bgr24','-f','rawvideo','-'],stdout=subprocess.PIPE)
enc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x744','-r','25','-i','-','-i',str(src),'-map','0:v:0','-map','1:a:0','-c:a','copy','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-preset','veryfast','-threads','8','-movflags','+faststart',str(dest/'comparison_250_vs_500.mp4')],stdin=subprocess.PIPE)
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
