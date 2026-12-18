from pathlib import Path
import numpy as np,cv2,json
p=Path(__file__).resolve().parent
w=p/'work';v=w/'expand';d=p/'expanded'
m=[e for e in map(json.loads,(d/'audit.jsonl').read_text().splitlines()) if e['review_case']]
for first in range(0,len(m),24):
    out=np.zeros((8*142,3*450,3),'uint8')
    for j,e in enumerate(m[first:first+24]):
        x=j//8*450;y=j%8*142
        with np.load(v/f"crop{e['origin_index']}.npz") as f:g=f['gray']
        k=min(max(4,e['peak']),7)
        cv2.putText(out,e['id'],(x,y+36),0,.44,(0,245,255))
        for a in range(2):
            cv2.putText(out,'AB'[a],(x+15,y+56+a*68),0,.4,(255,215,70))
            for h,i in enumerate([k-4,k-2,k-1,k,k+1,k+3]):
                tile=cv2.resize(g[a,i],(64,64))
                xx=x+51+h*66;yy=y+68*a
                out[yy:yy+64,xx:xx+64]=tile[:,:,None]
    cv2.imwrite(str(v/f'pairs{first//24}.jpg'),out)
