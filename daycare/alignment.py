from pathlib import Path
import cv2,numpy as np,json
root=Path(__file__).resolve().parent
src,=(Path.home()/'Downloads').glob('*Doggy Daycare*.mp4')
source=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,4])
clean=cv2.VideoCapture(str(root/'clean.mp4'))
assert source.get(5)==30
rows=[json.loads(r) for r in (root/'events.jsonl').read_text().splitlines()]
for j in [0,12,40,67,99,109,114,140,183,220,245,249]:
    r=rows[j]
    n=(r['first_frame']+r['end_frame'])//2
    source.set(1,n-2)
    clean.set(1,r['reel_first_frame']+n-r['first_frame'])
    f=clean.read()[1].astype(float)
    errors=[abs(f-cv2.resize(source.read()[1],(768,432),interpolation=cv2.INTER_AREA)).mean() for _ in range(5)]
    print(j,np.argmin(errors)-2,np.round(errors,1))
