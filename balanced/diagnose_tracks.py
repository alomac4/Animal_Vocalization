from pathlib import Path
import numpy as np,json,cv2,csv
p=Path(__file__).resolve().parent
w=p/'work'
d=p.parent/'test_video'
with open(d/'gated_scores.csv') as f:g={round(100*float(e['seconds'])):e for e in csv.DictReader(f) if e['event']}
tracks=[]
for sub in ('test960','dense'):
    base=w/sub
    with np.load(base/'features.npz') as f:
        move=f['motion'];masks=f['masks'];boxes=f['box'];points=f['landmarks']
    tiles=np.memmap(base/'tiles.bin','uint8','r',shape=(len(move),252,252,3))
    for e in json.loads((base/'events.json').read_text()):
        t=e['peak']
        if t not in g:continue
        z=g[t]
        for role,(a,b) in e['tracks'].items():
            head=move[a+5:a+10,1:3,2]
            ok=np.isfinite(head).any(axis=1).sum()
            peak=np.nanmax(head) if ok else 0
            r=dict(key=z['event']+role,t=t/100,role=role,usable=int(ok),max_motion=round(float(peak),3),head_gate=int(ok>=3 and peak>.45),muzzle_frames=int(masks[a+5:a+10,2].any((1,2)).sum()),landmarks=int(np.isfinite(points[a+5:a+10,0,0]).sum()))
            for name in ['250','500']:
                s=json.loads(z['local_scores_'+name])
                score=s[role]
                gap=score-max((v for k,v in s.items() if k!=role),default=-1)
                reason='single' if len(s)<2 else 'selected' if z[name+'_match']==role else 'outranked' if gap<0 else 'low_sync' if score<.48 else 'close_scores' if gap<.18 else 'head_gate' if not r['head_gate'] else 'rounding'
                r['sync'+name]=score
                r['result'+name]=reason
            tracks.append((r,cv2.resize(tiles[a+7],(110,110)),base,a))
tracks.sort(key=lambda q:(q[0]['t'],q[0]['role']))
with open(d/'track_audit.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(tracks[0][0]))
    writer.writeheader()
    writer.writerows(q[0] for q in tracks)
for j in range(0,len(tracks),90):
    canvas=np.zeros((9*132,10*110,3),'uint8')
    for k,(r,tile,_,_) in enumerate(tracks[j:j+90]):
        x=k%10*110;y=k//10*132
        canvas[y:y+110,x:x+110]=tile
        col=(40,255,40) if 'selected' in (r['result250'],r['result500']) else (70,70,250) if not r['head_gate'] else (220,220,220)
        cv2.putText(canvas,r['key'],(x+3,y+127),0,.52,col)
    cv2.imwrite(str(w/f'diag{j}.jpg'),canvas)
print(len(tracks))
