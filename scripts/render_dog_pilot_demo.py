"""Render a bounded offline diagnostic clip; predictions never establish sound source."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_audio_visual_events import read_json, write_atomic_new


def constant_timeline(frames):
    if not 2 <= len(frames) <= 96:
        raise ValueError('Expected2..96 original frames')
    times = [int(r['pts']) * Fraction(r['time_base']) for r in frames]
    duration = Fraction(frames[0]['duration'])
    if duration <= 0:
        raise ValueError('Nonpositive frame duration')
    for i, row in enumerate(frames):
        if Fraction(row['duration']) != duration or times[i] != times[0] + i * duration:
            raise ValueError('Variable cadence requires a VFR renderer')
        if i and row['original_frame_index'] != frames[i-1]['original_frame_index'] + 1:
            raise ValueError('Nonadjacent original frame indices')
    return times[0], duration


def render(args):
    import cv2
    import numpy as np
    prep, prep_hash = read_json(args.pilot/'preparation.json')
    analysis_path = args.analysis or args.pilot/'sparse-v1/analysis.json'
    analysis, analysis_hash = read_json(analysis_path)
    if analysis['preparation_sha256'] != prep_hash or analysis['source_sha256'] != prep['source_sha256']:
        raise ValueError('Analysis/preparation binding mismatch')
    if analysis.get('assigned_source_tracklet_id') is not None:
        raise ValueError('This diagnostic renderer only supports unknown source')
    view, view_hash = (read_json(args.view_mapping) if args.view_mapping else (None,None))
    if view and view['derived_source_sha256'] != prep['source_sha256']:
        raise ValueError('Derived view mapping source mismatch')
    parent_frames = {r['derived_frame_index']:r for r in view['derived_frame_map']} if view else {}
    start, delta = constant_timeline(prep['frames'])
    duration = delta * len(prep['frames'])
    if args.output.exists():
        raise ValueError('Output directory must be new')
    # Validate every bounded frame and its hash before creating an output.
    shape = None
    for row in prep['frames']:
        path = Path(row['path'])
        if path.stat().st_size > 32*1024*1024 or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('Frame size/hash failed')
        frame = np.load(path, allow_pickle=False, mmap_mode="r")
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or max(frame.shape[:2]) > 4096:
            raise ValueError('Expected bounded original BGR frame')
        if shape is None: shape = frame.shape
        if shape != frame.shape: raise ValueError('Frame dimensions changed')
    if args.source:
        if args.source.stat().st_size > 512*1024*1024 or hashlib.sha256(args.source.read_bytes()).hexdigest() != prep['source_sha256']:
            raise ValueError('Audio source binding failed')
        if Fraction(prep['audio']['stream_start_seconds']) != 0:
            raise ValueError('Nonzero audio origin requires explicit adapter')
    args.output.mkdir(parents=True)
    t = time.perf_counter()
    height, width = shape[:2]
    out_width = width + width % 2
    out_height = height + 112 + height % 2
    silent = args.output/'diagnostic-silent.mp4'
    command = ['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pixel_format','bgr24',
               '-video_size',f'{out_width}x{out_height}','-framerate',str(1/delta),'-i','pipe:0',
               '-an','-c:v','libx264','-threads','2','-preset','fast','-crf','20','-pix_fmt','yuv420p',str(silent)]
    observations = {}
    rois = {}
    for row in prep['observations']: observations.setdefault(row['original_frame_index'], []).append(row)
    for row in analysis['roi_observations']: rois[(row['original_frame_index'], row['tracklet_id'])] = row
    def box(canvas, coords, color, label):
        if len(coords) != 4 or not all(np.isfinite(v) for v in coords): raise ValueError('Invalid box')
        x1,y1,x2,y2 = [int(round(v)) for v in coords]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height): raise ValueError('Box outside original frame')
        cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
        cv2.putText(canvas,label,(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    with (args.output/'encode.log').open('wb') as log:
        process = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
        try:
            for row in prep['frames']:
                canvas = np.zeros((out_height,out_width,3),dtype=np.uint8)
                canvas[:height,:width] = np.load(row['path'],allow_pickle=False,mmap_mode='r')
                for obs in observations.get(row['original_frame_index'],[]):
                    track = obs['tracklet_id']; box(canvas,obs['box_xyxy'],(70,210,70),track)
                    roi = rois.get((row['original_frame_index'],track),{})
                    if roi.get('available'):
                        box(canvas,roi['proposed_head_box'],(230,170,30),'head prediction')
                        box(canvas,roi['proposed_mouth_box'],(0,190,255),'provisional mouth ROI')
                    else:
                        x,y=map(int,obs['box_xyxy'][:2])
                        reason=str(roi.get('reason','not_observed'))
                        display_reason={'missing_dog_or_previous_region':'no tracked box or prior ROI','not_observed':'no tracked box or prior ROI'}.get(reason,reason)
                        label='ROI unavailable: '+display_reason
                        cv2.putText(canvas,label,(x,min(height-5,y+20)),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,150,255),1,cv2.LINE_AA)
                timestamp = int(row['pts'])*Fraction(row['time_base'])
                frame_caption=f'Original source frame {row["original_frame_index"]} | PTS {row["pts"]} x {row["time_base"]} | {float(timestamp):.3f}s'
                if view:
                    parent=parent_frames[row['original_frame_index']]
                    if int(parent['derived_pts'])*Fraction(parent['derived_time_base']) != timestamp:
                        raise ValueError('Derived frame native clock mismatch')
                    frame_caption=f'Derived frame {row["original_frame_index"]} | parent frame {parent["parent_original_frame_index"]} | derived {float(timestamp):.3f}s'
                lines = [frame_caption,
                         ('SOURCE UNKNOWN | boxes and mouth ROIs are unreviewed predictions' if observations.get(row['original_frame_index']) else 'SOURCE UNKNOWN | no tracked boxes; visibility not established'),
                         'Audio: container timing only; physical synchronization unverified' if args.source else 'Silent diagnostic: original audio omitted']
                for i,line in enumerate(lines):
                    cv2.putText(canvas,line,(12,height+25+i*30),cv2.FONT_HERSHEY_SIMPLEX,.51,(240,240,240),1,cv2.LINE_AA)
                process.stdin.write(canvas.tobytes())
            process.stdin.close()
            if process.wait(timeout=60): raise RuntimeError('Video encoding failed; see encode.log')
        finally:
            if process.poll() is None: process.kill(); process.wait()
    final = silent
    sample_start = None
    if args.source:
        rate = prep['audio']['sample_rate']
        sample_start = round(start*rate)
        sample_end = round((start+duration)*rate)
        final = args.output/'diagnostic-with-audio.mp4'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(silent),'-i',str(args.source),
            '-filter_complex',f'[1:{prep["analyzed_audio_stream_index"]}]atrim=start_sample={sample_start}:end_sample={sample_end},asetpts=PTS-STARTPTS[a]',
            '-map','0:v:0','-map','[a]','-c:v','copy','-c:a','aac','-threads','2','-t',str(float(duration)),str(final)],check=True,timeout=60)
    probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-show_format','-of','json',str(final)],timeout=30))
    video = next(s for s in probe['streams'] if s['codec_type']=='video')
    if int(video['nb_read_frames']) != len(prep['frames']) or Fraction(video['avg_frame_rate']) != 1/delta:
        raise ValueError('Encoded frame count/cadence mismatch')
    audios = [s for s in probe['streams'] if s['codec_type']=='audio']
    if len(audios) != int(bool(args.source)):
        raise ValueError('Encoded audio stream count mismatch')
    if audios and (int(audios[0].get('nb_read_frames',0)) <= 0 or abs(Fraction(audios[0]['duration'])-duration) > delta+Fraction(1024,prep['audio']['sample_rate'])):
        raise ValueError('Encoded audio has no frames or mismatched duration')
    report = {'source_sha256':prep['source_sha256'],'preparation_sha256':prep_hash,'analysis_sha256':analysis_hash,
        'output':str(final),'output_sha256':hashlib.sha256(final.read_bytes()).hexdigest(),
        'original_interval_seconds':[str(start),str(start+duration)],'frame_duration_seconds':str(delta),
        'output_frame_mapping':[{'output_frame_index':i,**{k:r[k] for k in ('original_frame_index','pts','time_base','duration','sha256')}} for i,r in enumerate(prep['frames'])],
        'parent_view_mapping_sha256':view_hash,
        'parent_source_sha256':view['parent_source_sha256'] if view else None,
        'parent_frame_mapping':[parent_frames[r['original_frame_index']] for r in prep['frames']] if view else None,
        'audio_stream_index':prep['analyzed_audio_stream_index'] if args.source else None,
        'audio_start_original_sample':sample_start,'audio_rounding':'nearest sample; AAC output may add codec padding',
        'assigned_source_tracklet_id':None,'physical_av_offset_verified':False,'mouth_roi_verified':False,
        'available_motion_pairs':analysis.get('sparse_available_motion_pairs'),
        'roi_reason_counts':analysis.get('sparse_roi_reason_counts'),
        'wall_seconds':time.perf_counter()-t,'probe':probe,
        'limitations':['Offline diagnostic rendering, not model speed or attribution accuracy.',
                       'Temporary track IDs are not persistent animal identities.','No sample-to-session annotation mapping established.']}
    write_atomic_new(args.output/'render-report.json',report)
    print(json.dumps({'output':str(final),'frames':len(prep['frames']),'duration_seconds':str(duration),'audio_included':bool(args.source)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,required=True);parser.add_argument('--analysis',type=Path)
    parser.add_argument('--source',type=Path);parser.add_argument('--view-mapping',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try: render(args)
    except (ValueError,KeyError,OSError,RuntimeError,subprocess.SubprocessError) as exc: parser.exit(2,f'Diagnostic render failed: {exc}\n')


if __name__ == '__main__': main()
