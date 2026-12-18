from pathlib import Path
import json,numpy as np,cv2
p=Path(__file__).resolve().parent
v=p/'work/expand'
passed={e['t'] for e in json.loads((p/'work/dense/gate.json').read_text()) if not e['reason']}
external=[]
for sub in ('test960','dense'):
    w=p/'work'/sub
    rows=json.loads((w/'tiles.json').read_text())
    tiles=np.memmap(w/'tiles.bin','uint8','r',shape=(len(rows),252,252,3))
    for e in json.loads((w/'curves.json').read_text()):
        if e['peak'] not in passed:continue
        for role,(a,b) in e['tracks'].items():
            idx=3000+len(external)
            tr=tiles[a+1:b-1]
            gray=np.array([cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(128,128),interpolation=cv2.INTER_AREA) for im in tr])
            np.savez(v/f'crop{idx}.npz',gray=gray[None],anchors=tr[[2,6,10]][None],peak=e['peak'],bounds=np.array([r[4:] for r in rows[a+1:b-1]])[None],first=rows[a+1][2])
            external.append(dict(idx=idx,role=role,peak=e['peak'],audio=e['audio']))
assert len(external)==182
(v/'external.json').write_text(json.dumps(external))
