import cv2,numpy as np,json
from pathlib import Path
root=Path(__file__).parent
c=cv2.VideoCapture(str(root/'clean.mp4'))
src=cv2.VideoCapture(str(Path.home()/'Downloads/Dogs Playing for 7 Hours.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,5])
rows=sorted([json.loads(z) for z in (root/'barks_500.jsonl').read_text().splitlines() if json.loads(z)['source']=='play'],key=lambda e:e['peak_cs'])
for e in rows[::29]+[rows[-1]]:
    n=round(e['peak_cs']/4)
    c.set(1,e['reel_first_frame']+n-e['start_cs']//4)
    f=c.read()[1].astype(float)
    k=round(n*2400/1001)
    src.set(1,k-2)
    mae=[abs(f-cv2.resize(src.read()[1],(640,360),interpolation=cv2.INTER_AREA)).mean() for _ in range(5)]
    print(e['id'],np.argmin(mae)-2,round(mae[2],2))
    assert mae[2]<8 and mae[2]-min(mae)<1
print('unique timestamps',len({e['peak_cs'] for e in rows}))
print('min interval',min(y['peak_cs']-x['peak_cs'] for x,y in zip(rows,rows[1:])))
