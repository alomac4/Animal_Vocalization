from pathlib import Path
import cv2,numpy as np,json
w=Path(__file__).parent/'work'
src=sorted((Path.home()/'Downloads').glob('*.mp4'))
(w/'sources.json').write_text(json.dumps([str(s) for s in src]))
for j,s in enumerate(src):
    c=cv2.VideoCapture(str(s))
    print(j,s.name[:12].encode('ascii','replace'),c.get(3),c.get(4),c.get(5),c.get(7)/c.get(5))
    tiles=[]
    for k in range(6):
        c.set(1,int(c.get(7)*(k+.45)/6))
        ok,f=c.read()
        tiles.append(cv2.resize(f,(160,90)) if ok else np.zeros((90,160,3),np.uint8))
    if not j:grid=[]
    grid.append(np.hstack(tiles))
cv2.imwrite(str(w/'sources.jpg'),np.vstack(grid))
