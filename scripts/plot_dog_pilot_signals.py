"""Plot actual provisional signals on native clocks; no source ranking or labels."""
import argparse
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_audio_visual_events import read_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot',required=True,type=Path)
    parser.add_argument('--analysis',type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    try:
        if args.output.exists():raise ValueError('Output already exists')
        prep,ph=read_json(args.pilot/'preparation.json');report,rh=read_json(args.analysis or args.pilot/'analysis-v3.json')
        if report['preparation_sha256']!=ph or report['source_sha256']!=prep['source_sha256']:
            raise ValueError('Signal report belongs to another preparation/source')
        import numpy as np
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        start,end=[float(Fraction(value)) for value in report['source_video_interval_seconds']]
        frame_times={r['original_frame_index']:float(Fraction(r['pts'])*Fraction(r['time_base'])) for r in prep['frames']}
        tracks=sorted({r['tracklet_id'] for r in report['motion_pairs']})
        if len(tracks)>32:raise ValueError('Plot track budget exceeded')
        audio=prep['audio'];rate=audio['sample_rate'];origin=float(Fraction(audio['stream_start_seconds']))
        ax_time=np.array([(r['start_sample']+r['end_sample'])/(2*rate)+origin for r in audio['envelope']])
        ax_value=np.array([r['rms'] for r in audio['envelope']]);mask=(ax_time>=start)&(ax_time<=end)
        figure,axes=plt.subplots(len(tracks)+1,1,figsize=(12,2*(len(tracks)+1)),sharex=True,layout='constrained')
        axes=np.atleast_1d(axes)
        axes[0].plot(ax_time[mask],ax_value[mask],color='black',lw=1.2,label='Audio RMS, original 20 ms supports')
        for window in prep['audio_windows']:
            if window['hierarchy']['bark_candidate']:
                a,b=float(Fraction(window['start_seconds'])),float(Fraction(window['end_seconds']))
                axes[0].axvspan(a,b,color='orange',alpha=.18)
        axes[0].set_ylabel('Audio RMS');axes[0].legend(loc='upper right',fontsize=8)
        axes[0].set_title('Unlabeled dog pilot: orange = coarse pretrained bark candidate; physical AV alignment unverified',fontsize=10)
        for axis,track in zip(axes[1:],tracks):
            rows=[r for r in report['motion_pairs'] if r['tracklet_id']==track]
            x=[frame_times[r['original_frame_index']] for r in rows]
            for key,label,color in [('compensated_motion','Mouth-region residual','#0072B2'),
                                    ('compensated_global_motion','Non-mouth head residual','#D55E00'),
                                    ('whole_dog_motion','Whole-dog raw motion','#009E73')]:
                y=[np.nan if r.get(key) is None else r[key] for r in rows]
                if not np.isnan(y).all():axis.plot(x,y,label=label,color=color,lw=1)
            axis.set_ylabel('Pixel MAD [0,1]');axis.set_title(track+' — temporary tracklet; ROI/visibility unverified',loc='left',fontsize=9)
            if axis.lines:axis.legend(loc='upper right',fontsize=7,ncol=3)
            else:axis.text(.5,.5,'No usable region-motion measurements',ha='center',transform=axis.transAxes,fontsize=9)
            axis.grid(alpha=.2)
        axes[-1].set_xlabel('Original container presentation time (seconds); zero correction for visualization only')
        axes[-1].set_xlim(start,end)
        figure.suptitle('Provisional region motion ≠ mouth opening ≠ barking source. Missing values remain gaps.',fontsize=12)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(dir=args.output.parent,suffix='.png',delete=False) as handle:temporary=Path(handle.name)
            figure.savefig(temporary,dpi=130,metadata={'Description':f'Preparation SHA256 {ph}; analysis SHA256 {rh}; source unassigned'})
            os.link(temporary,args.output)
        finally:
            plt.close(figure)
            if temporary is not None:temporary.unlink(missing_ok=True)
    except (OSError,ValueError,KeyError,TypeError) as exc:parser.exit(2,f'Pilot plot failed: {exc}\n')


if __name__=='__main__':main()
