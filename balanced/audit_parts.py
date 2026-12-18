from pathlib import Path
import cv2,numpy as np,json,subprocess,wave,sys
p=Path(__file__).resolve().parent
dst=p/'parts'
read=lambda path:list(map(json.loads,path.read_text().splitlines()))
e=read(dst/'index_500.jsonl')
assert read(dst/'index_250.jsonl')==e[:250]
with np.load(dst/'features.npz') as f:d=dict(f)
assert all(len(v)==14963 for v in d.values())
counts=np.unpackbits(d['masks'],axis=-1,count=126).sum((2,3))
for j in range(1,6):assert not np.any(d['masks'][:,j]&~d['masks'][:,0])
assert np.all(np.abs(d['anchor_offset'])<=3)
used=np.zeros(len(counts),int)
assert len(e)==500
for row,original in zip(e,read(p/'barks_500.jsonl')):
    assert not row['training_approved']
    assert row==dict(original,feature_rows=row['feature_rows'])
    for role,(a,b) in row['feature_rows'].items():
        used[a:b]+=1
        assert (d['event'][a:b]==row['id']).all() and (d['role'][a:b]==role).all()
        fr=d['frame'][a:b]
        assert np.all(np.diff(fr)==1) and row['clip_start']<=fr[0]<=fr[-1]<row['clip_end']
        sel=d['phase'][a:b]==0
        assert fr[sel].tolist()==list(range(row['reel_first_frame'],row['reel_end_frame']))
        assert d['box'][a:b][sel].tolist()==row['box_xyxy' if role=='A' else 'second_xyxy']
        assert not np.isfinite(d['motion'][a]).any()
        if row['region']=='head':assert not counts[a:b,3:].any()
assert (used==1).all()
valid=counts>0
fields=['outline','head','muzzle','back','hind_legs','tail','face_points','lower_face_motion']
present=np.column_stack([valid,np.isfinite(d['landmarks'][:,0,0]),np.isfinite(d['lower_face_residual'])])
report={}
for size in [250,500]:
    for role in 'AB':
        indices=[np.arange(*z['feature_rows'][role]) for z in e[:size] if role in z['feature_rows']]
        rows=[present[g][d['phase'][g]==0] for g in indices]
        report[str(size)+role]={'tracks':len(rows),'frames':sum(map(len,rows))}
        for mode,vals in [('any_frame',[r.any(0) for r in rows]),('all_frames',[r.all(0) for r in rows]),('frame_count',np.concatenate(rows))]:
            report[str(size)+role][mode]=dict(zip(fields,np.sum(vals,0).tolist()))
print(report['500A'],report['500B'])
(dst/'coverage.json').write_text(json.dumps(report,indent=2))
if '--data' in sys.argv:sys.exit()
cap=cv2.VideoCapture(str(dst/'preview.mp4'))
assert cap.get(5)==25 and cap.get(7)==9670
assert sum(cap.grab() for _ in range(9670))==9670
with wave.open(str(p/'work/sound.wav')) as f:
    x=np.frombuffer(f.readframes(f.getnframes()),'<i2')
y=np.frombuffer(subprocess.check_output([str(p.parent/'backend/tools/ffmpeg/ffmpeg.exe'),'-v','error','-i',str(dst/'preview.mp4'),'-f','s16le','-ac','1','-ar','16000','-']),'<i2')[:len(x)]
corr=np.corrcoef(x,y)[0,1]
assert corr>.98
print('9670 frames checked. Audio correlation',corr)
