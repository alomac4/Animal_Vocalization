from pathlib import Path
import cv2,subprocess,numpy as np,json,collections
p=Path(__file__).resolve().parent
dst=p/'parts'
cv2.setNumThreads(1)
with np.load(dst/'features.npz') as f:
    ids,roles,frames,phase,crop,masks,lm=[f[k] for k in ('event','role','frame','phase','crop','masks','landmarks')]
events={e['id']:e for e in map(json.loads,(dst/'index_500.jsonl').read_text().splitlines())}
byframe=collections.defaultdict(list)
for i,n in enumerate(frames):byframe[n].append(i)
colors=[(80,205,70),(45,75,245),(35,160,255),(245,110,110),(220,75,245)]
lines=[(60,220,255),(255,218,77)]
white=(244,241,232)
def label(img,text,pos,scale=.46,col=white):
    cv2.putText(img,text,pos,0,scale,(18,17,11),3,cv2.LINE_AA)
    cv2.putText(img,text,pos,0,scale,col,1,cv2.LINE_AA)
def draw(a,m,idx,zoom=False):
    h,b=a.shape[:2]
    dog=cv2.resize(m[0],(b,h),interpolation=cv2.INTER_NEAREST)
    for part,color in zip(m[1:],colors):
        if not part.any():continue
        keep=cv2.resize(part,(b,h),interpolation=cv2.INTER_NEAREST)>0
        a[keep]=a[keep]*.43+np.array(color)*.57
    if dog.any():
        cv2.drawContours(a,cv2.findContours(dog,cv2.RETR_EXTERNAL,2)[0],-1,lines[idx],2 if zoom else 1,cv2.LINE_AA)
    elif zoom:label(a,'Mask unknown',(10,207))
def render(im,n):
    out=np.full((456,868,3),(37,27,20),np.uint8)
    out[:360,:640]=im
    entries=byframe[n]
    if not entries:return out
    focus=min(entries,key=lambda i:(abs(phase[i]),abs(n-(events[ids[i]]['reel_first_frame']+events[ids[i]]['reel_end_frame']-1)/2)))
    eid=ids[focus]
    e=events[eid]
    for i in entries:
        if ids[i]!=eid:continue
        idx=int(roles[i]=='B')
        x,y,s=crop[i]
        m=np.unpackbits(masks[i],axis=-1)[:,:,:126]
        zoom=cv2.warpAffine(im,np.float32([[1,0,-x],[0,1,-y]])*228/s,(228,228))
        draw(zoom,m,idx,True)
        if np.isfinite(lm[i]).all():
            for j,(a,b) in enumerate(np.rint((lm[i]-[x,y])*228/s).astype(int)):
                cv2.circle(zoom,(a,b),2 if j>=35 else 1,(15,15,15),-1)
                cv2.circle(zoom,(a,b),1 if j>=35 else 0,white,-1)
        label(zoom,'B   /   other dog' if idx else 'A   /   candidate',(9,19),.49,lines[idx])
        out[idx*228:idx*228+228,640:]=zoom
        left,top=max(0,x),max(0,y)
        right,bot=min(x+s,640),min(y+s,360)
        tile=np.zeros((s,s,3),np.uint8)
        region=tile[top-y:bot-y,left-x:right-x]
        region[:]=out[top:bot,left:right]
        draw(tile,m,idx)
        out[top:bot,left:right]=region
    if 'B' not in e['feature_rows']:
        label(out,'No second track',(674,336),.52)
        label(out,'Head crop only',(674,364))
    st=['EVENT','AFTER','BEFORE'][phase[focus]]
    label(out,f'{eid}    /    {e["scenario"]}    /    {st}',(14,388),.58)
    label(out,f'frame {n}   |   unverified',(413,387))
    for j,(name,x) in enumerate(zip(['Head','Muzzle','Back*','Hind legs','Tail'],[14,111,220,325,459])):
        cv2.circle(out,(x+6,420),6,colors[j],-1,cv2.LINE_AA)
        label(out,name,(x+19,426),.49)
    label(out,'*estimated',(533,426),.42)
    a,b=e['reel_first_frame'],e['reel_end_frame']
    def px(frame):return int(14+608*(frame-a+5)/(b-a+10))
    cv2.line(out,(14,443),(622,443),(92,86,83),3)
    cv2.line(out,(px(a),443),(px(b),443),lines[0],3)
    cv2.circle(out,(px(n+.5),443),5,white,-1)
    return out
ff=p.parent/'backend/tools/ffmpeg/ffmpeg.exe'
cap=cv2.VideoCapture(str(p/'clean.mp4'))
proc=subprocess.Popen([str(ff),'-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','868x456','-r','25','-i','-','-i',str(p/'work/sound.wav'),'-c:v','libx264','-threads','5','-preset','veryfast','-g','25','-crf','16','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-movflags','+faststart',str(dst/'preview.mp4')],stdin=subprocess.PIPE)
for n in range(9670):
    ok,im=cap.read()
    assert ok
    a=render(im,n)
    proc.stdin.write(a.tobytes())
    for eid in ('B307','B059','B069','B021'):
        if n==(events[eid]['reel_first_frame']+events[eid]['reel_end_frame'])//2:
            cv2.imwrite(str(dst/(eid+'.jpg')),a)
proc.stdin.close()
assert proc.wait()==0
page=(p/'review.html').read_text('utf8').replace('Dog caller review','Dog motion review')
coverage={}
for eid,e in events.items():
    coverage[eid]={}
    for role,(start,end) in e['feature_rows'].items():
        g=np.arange(start,end)
        active=g[phase[g]==0]
        coverage[eid][role]=masks[active].any((2,3)).sum(0).tolist()+[int(np.isfinite(lm[active,0,0]).sum())]
page=page.replace('const rows=', 'const coverage='+json.dumps(coverage)+';const rows=')
page=page.replace('<h2>Who barked?', '<h2>Frames with estimates</h2><div id="parts"></div><h2>Who barked?')
page=page.replace(" v.pause()\n v.currentTime=play", """ const length=e.reel_end_frame-e.reel_first_frame
 const values=coverage[e.id]
 $('parts').innerHTML='<table style="width:100%;font-size:14px"><tr><th align=left>Region</th><th>A</th><th>B</th></tr>'+['Outline','Head','Muzzle','Upper back','Hind legs','Tail','Face points'].map((name,j)=>'<tr><td>'+name+'</td>'+['A','B'].map(role=>'<td align=center>'+(values[role]?values[role][j]+'/'+length:'—')+'</td>').join('')+'</tr>').join('')+'</table>'
 v.pause()
 v.currentTime=play""")
assert "$('parts').innerHTML" in page
page=page.replace("filter('B069')","filter('B059')").replace('reel_first_frame-6','reel_first_frame-5').replace('reel_end_frame+6','reel_end_frame+5')
a=page.index('<p><strong>Yellow')
b=page.index('</p>',a)
page=page[:a]+"""<p><strong>Yellow outline A</strong> is a possible caller. <b>Blue outline B</b> is another dog. Either, both or neither may be barking. The colors inside each outline show estimated parts. White dots are predicted face landmarks. The orange back strip approximates the upper torso. Missing colors mean unknown."""+page[b:]
(dst/'review.html').write_text(page,'utf8')
