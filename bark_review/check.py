from pathlib import Path
import numpy as np, cv2, json
root=Path(__file__).parent
cache=root/'cache'
rows=[json.loads(s) for s in (root/'barks_500.jsonl').read_text().splitlines()]
assert (root/'barks_500.jsonl').read_bytes().startswith((root/'barks_250.jsonl').read_bytes())
canvas=np.zeros((50*64,10*112,3),'uint8')
for k in sorted(set(r['source'] for r in rows)):
    cap=cv2.VideoCapture(str(cache/f'{k}.mp4'))
    assert cap.isOpened()
    for j,r in enumerate(sorted(rows,key=lambda e:(e['source'],e['peak_s']))):
        if r['source']!=k:continue
        cap.set(0,r['preview_s']*1000)
        ok,f=cap.read()
        assert ok and abs(cap.get(0)/1000-r['preview_s'])<.06
        a=cv2.resize(f,(112,64),interpolation=cv2.INTER_AREA)
        for m in r['markers']:
            cv2.circle(a,(round(m['x']*112),round(m['y']*64)),9,(0,255,255),1)
        cv2.putText(a,str(j),(0,62),0,.35,(0,255,255),1)
        y,x=j//10*64,j%10*112
        canvas[y:y+64,x:x+112]=a
    cap.release()
for i in range(5):cv2.imwrite(str(cache/f'qa{i}.jpg'),canvas[i*640:i*640+640])
