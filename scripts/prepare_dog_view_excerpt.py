"""Create a bounded manual-view excerpt with explicit parent/native-clock mapping.

A view rectangle is a caller-supplied crop, never a dog identity or source label.
Derived video frame IDs start at zero and remain separate from parent frame IDs.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_audio_visual_events import write_atomic_new
from backend.audio_visual.media import run_tool


def excerpt_mapping(frames, first, end, rectangle, width, height, sample_rate, audio_origin):
    if isinstance(first,bool) or isinstance(end,bool) or not isinstance(first,int) or not isinstance(end,int) or not 0 <= first < end <= len(frames):
        raise ValueError('Invalid parent original frame interval')
    if len(rectangle)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in rectangle):
        raise ValueError('Expected integer view rectangle')
    x1,y1,x2,y2=rectangle
    if not (0<=x1<x2<=width and 0<=y1<y2<=height) or any(v%2 for v in rectangle):
        raise ValueError('View must be in bounds with even dimensions for yuv420p')
    chosen=frames[first:end]
    # Full excerpts may contain up to20seconds, unlike the96frame analysis renderer.
    start=Fraction(chosen[0]['pts'])*Fraction(chosen[0]['time_base'])
    delta=Fraction(chosen[0]['duration'])
    if delta<=0 or delta*len(chosen)>20:
        raise ValueError('Expected positive cadence and at most20seconds')
    mapping=[]
    for i,row in enumerate(chosen):
        pts=Fraction(row['pts'])*Fraction(row['time_base'])
        if Fraction(row['duration'])!=delta or pts!=start+i*delta or row['original_frame_index']!=first+i:
            raise ValueError('Parent frames must be adjacent with constant native cadence')
        mapping.append({'derived_frame_index':i,'derived_pts_seconds':str(i*delta),
            'parent_original_frame_index':row['original_frame_index'],'parent_pts':row['pts'],'parent_time_base':row['time_base']})
    relative=start-Fraction(audio_origin)
    if relative<0 or not isinstance(sample_rate,int) or not 1<=sample_rate<=192000:
        raise ValueError('Invalid selected audio clock')
    sample_start=round(relative*sample_rate)
    sample_end=round((relative+delta*len(chosen))*sample_rate)
    return {'parent_interval_seconds':[str(start),str(start+delta*len(chosen))],
        'derived_frame_duration_seconds':str(delta),'derived_frame_map':mapping,
        'audio_start_sample':sample_start,'audio_end_sample_exclusive':sample_end,
        'audio_start_rounding_error_seconds':str(Fraction(sample_start,sample_rate)-relative),
        'audio_end_rounding_error_seconds':str(Fraction(sample_end,sample_rate)-(relative+delta*len(chosen)))}


def prepare(args):
    if args.output.exists():raise ValueError('Output directory must be new')
    if args.source.stat().st_size>512*1024*1024:raise ValueError('Source exceeds512MiB')
    digest=hashlib.sha256(args.source.read_bytes()).hexdigest()
    if digest!=args.source_sha256:raise ValueError('Parent source hash mismatch')
    raw=run_tool(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-show_streams','-of','json',str(args.source)],timeout=30,max_bytes=1024*1024)
    streams=json.loads(raw)['streams'];videos=[s for s in streams if s['codec_type']=='video']
    if len(videos)!=1:raise ValueError('Expected one parent video stream')
    video=videos[0];audio=next((s for s in streams if s['index']==args.audio_stream_index and s['codec_type']=='audio'),None)
    if audio is None:raise ValueError('Explicit selected audio stream missing')
    width,height=int(video['width']),int(video['height']);rate=int(audio['sample_rate'])
    if max(width,height)>4096 or int(audio['channels'])>8:raise ValueError('Source dimensions/channels exceed bounds')
    # Bounded probe supports up to1hour source, at most108000original frame rows.
    if float(video.get('duration',0))>3600:raise ValueError('Source exceeds bounded frame probe duration')
    raw=run_tool(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams',str(video['index']),'-show_frames',
        '-show_entries','frame=best_effort_timestamp,pkt_duration','-of','json',str(args.source)],timeout=60,max_bytes=32*1024*1024)
    if len(raw)>32*1024*1024:raise ValueError('Frame probe exceeds32MiB')
    rows=json.loads(raw)['frames']
    if len(rows)>108000:raise ValueError('Too many original frames')
    frames=[{'original_frame_index':i,'pts':int(r['best_effort_timestamp']),
        'time_base':video['time_base'],'duration':str(int(r['pkt_duration'])*Fraction(video['time_base']))} for i,r in enumerate(rows)]
    mapped=excerpt_mapping(frames,args.first_frame,args.end_frame,args.rectangle,width,height,rate,audio['start_time'])
    delta=Fraction(mapped['derived_frame_duration_seconds']);count=args.end_frame-args.first_frame
    x1,y1,x2,y2=args.rectangle
    args.output.mkdir(parents=True);dest=args.output/'view-excerpt.mp4'
    # trim uses decoded original frame ordinals. Audio uses native sample ordinals;
    # both derived streams receive zero origin explicitly. No input seeking/FPS guess.
    graph=(f'[0:{video["index"]}]trim=start_frame={args.first_frame}:end_frame={args.end_frame},'
        f'crop={x2-x1}:{y2-y1}:{x1}:{y1},setpts=PTS-STARTPTS[v];'
        f'[0:{args.audio_stream_index}]atrim=start_sample={mapped["audio_start_sample"]}:end_sample={mapped["audio_end_sample_exclusive"]},asetpts=PTS-STARTPTS[a]')
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-protocol_whitelist','file,pipe','-i',str(args.source),'-filter_complex',graph,
        '-map','[v]','-map','[a]','-c:v','libx264','-threads','2','-preset','fast','-crf','18',
        '-pix_fmt','yuv420p','-fps_mode','passthrough','-c:a','aac',str(dest)],check=True,timeout=120)
    probe=json.loads(run_tool(['ffprobe','-v','error','-protocol_whitelist','file,pipe','-count_frames','-show_streams','-of','json',str(dest)],timeout=30,max_bytes=1024*1024))
    vs=[s for s in probe['streams'] if s['codec_type']=='video'];aus=[s for s in probe['streams'] if s['codec_type']=='audio']
    if len(vs)!=1 or len(aus)!=1 or int(vs[0]['nb_read_frames'])!=count or (int(vs[0]['width']),int(vs[0]['height']))!=(x2-x1,y2-y1):raise ValueError('Derived dimensions/stream/framecount mismatch')
    if Fraction(vs[0]['avg_frame_rate'])!=1/delta or abs(Fraction(vs[0]['duration'])-count*delta)>delta:raise ValueError('Derived video cadence/duration mismatch')
    if int(aus[0].get('nb_read_frames',0))<=0 or abs(Fraction(aus[0]['duration'])-count*delta)>delta+Fraction(1024,rate):raise ValueError('Derived audio duration mismatch')
    derived_rows=json.loads(run_tool(['ffprobe','-v','error','-protocol_whitelist','file,pipe',
        '-select_streams',str(vs[0]['index']),'-show_frames','-show_entries',
        'frame=best_effort_timestamp,pkt_duration','-of','json',str(dest)],timeout=30,max_bytes=1024*1024))['frames']
    if len(derived_rows)!=count:raise ValueError('Derived PTS row count mismatch')
    derived_base=Fraction(vs[0]['time_base'])
    for i,row in enumerate(derived_rows):
        pts=int(row['best_effort_timestamp']);frame_duration=int(row['pkt_duration'])*derived_base
        if pts*derived_base!=i*delta or frame_duration!=delta:
            raise ValueError('Derived native PTS differ from expected frame map')
        mapped['derived_frame_map'][i].update(derived_pts=pts,derived_time_base=str(derived_base),
            derived_duration_seconds=str(frame_duration))
    if hashlib.sha256(args.source.read_bytes()).hexdigest()!=digest:raise ValueError('Parent changed during extraction')
    report={'schema_version':'dog_manual_view_excerpt_v1','parent_source_sha256':digest,
        'derived_source_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'derived_source_path':str(dest),
        'parent_video_stream_index':video['index'],'parent_audio_stream_index':args.audio_stream_index,
        'derived_video_stream_index':vs[0]['index'],'derived_audio_stream_index':aus[0]['index'],
        'parent_rectangle_xyxy':args.rectangle,'rectangle_provenance':'caller_supplied_manual_view_not_dog_identity',
        'parent_audio_sample_rate':rate,'parent_audio_origin_seconds':audio['start_time'],**mapped,
        'probe':probe,'assigned_source_tracklet_id':None,'physical_av_offset_verified':False,
        'limitations':['Derived frame IDs are not parent original frame IDs.',
            'Container clocks only; no measured physical synchronization.',
            'Re-encoded visual pixels and AAC samples differ from parent bytes.',
            'No source identity, mouth visibility or vocalizer ground truth.']}
    write_atomic_new(args.output/'view-mapping.json',report)
    print(json.dumps({'output':str(dest),'frames':count,'parent_interval_seconds':mapped['parent_interval_seconds']}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--source-sha256',required=True)
    p.add_argument('--audio-stream-index',type=int,required=True);p.add_argument('--first-frame',type=int,required=True)
    p.add_argument('--end-frame',type=int,required=True);p.add_argument('--rectangle',nargs=4,type=int,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    try:prepare(args)
    except (ValueError,KeyError,OSError,RuntimeError,subprocess.SubprocessError) as exc:p.exit(2,f'View extraction failed: {exc}\n')


if __name__=='__main__':main()
