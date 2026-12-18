"""Compare AVISM masks under changes of audio. No ground truth assumed."""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent/'work/avism'
with (root/'timeline.csv').open() as f:
    timeline = list(csv.DictReader(f))


def load(mode,model,clip):
    with np.load(root/mode/'full'/model/(clip+'.npz')) as z:
        return {int(track[0]):m for track,m in zip(z['tracks'],z['masks'])}


def compare(a,b,n):
    # Overlap in matching decoder slots. Empty/empty observations have no IoU.
    num = np.zeros(n,dtype=np.int64)
    den = num.copy()
    counts = num.copy()
    for key in a.keys() | b.keys():
        x,y = a.get(key,False),b.get(key,False)
        num += (x & y).sum((1,2))
        den += (x | y).sum((1,2))
        if key in a:
            counts += x.any((1,2))
    return counts,num,den


results = []
for model in ['R50','SwinL']:
    for control in ['zero_control','shifted']:
        rows = []
        for clip in sorted(set(r['clip'] for r in timeline)):
            a,b = [load(mode,model,clip) for mode in ('audio',control)]
            frame_rows = [r for r in timeline if r['clip']==clip]
            counts,num,den = compare(a,b,len(frame_rows))
            for r,c,i,u in zip(frame_rows,counts,num,den):
                rows.append(dict(model=model,control=control,second=r['second'],candidates=int(r['count']),
                                 audio_masks=c,intersection=i,union=u,slot_iou=round(i/u,6) if u else ''))
        results.extend(rows)
        print(model,control)
        for group,subset in [('all',rows),('candidate',[r for r in rows if r['candidates']]),
                             ('no candidate',[r for r in rows if not r['candidates']])]:
            n = np.array([r['audio_masks'] for r in subset])
            total = sum(r['union'] for r in subset)
            print(group,len(n),'any',(n>0).sum(),'multi',(n>1).sum(),
                  'slot IoU', round(sum(r['intersection'] for r in subset)/total,5) if total else None)
with (root/'audio/full/comparison.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f,results[0].keys())
    writer.writeheader()
    writer.writerows(results)
