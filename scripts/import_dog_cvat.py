"""Import sparse dog CVAT labels against an existing original-frame clock table.

No media decoding, interpolation, model inference or trusted-label promotion.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.cvat import parse_cvat_video,MAX_XML_BYTES
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',required=True,type=Path)
    parser.add_argument('--recording-metadata',required=True,type=Path)
    parser.add_argument('--recording-id',required=True)
    parser.add_argument('--width',required=True,type=int);parser.add_argument('--height',required=True,type=int)
    parser.add_argument('--original-frame-offset',type=int,default=0)
    parser.add_argument('--dog-label',action='append',dest='dog_labels')
    parser.add_argument('--vocalization-attribute',default='Vocalization')
    parser.add_argument('--barking-value',default='Barking')
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    try:
        if args.output.exists():raise ValueError('Output already exists')
        if not args.annotations.is_file() or args.annotations.stat().st_size>MAX_XML_BYTES:
            raise ValueError('CVAT XML input exceeds budget')
        with args.annotations.open('rb') as handle:raw=handle.read(MAX_XML_BYTES+1)
        metadata,digest=read_json(args.recording_metadata)
        if not isinstance(metadata,dict) or metadata.get('schema_version')!='1.0':raise ValueError('Unsupported recording metadata')
        table=metadata.get('video_pts')
        if not isinstance(table,list) or type(metadata.get('video_frame_count')) is not int or metadata['video_frame_count']!=len(table):
            raise ValueError('Missing or incomplete original frame table')
        frames=[VideoFrame(**row) for row in table]
        report=parse_cvat_video(raw,recording_id=args.recording_id,source_sha256=metadata['source_sha256'],
            frames=frames,width=args.width,height=args.height,original_frame_offset=args.original_frame_offset,
            allowed_labels=tuple(args.dog_labels or ['dog']),vocalization_attribute=args.vocalization_attribute,
            barking_value=args.barking_value)
        report['recording_metadata_sha256']=digest
        write_atomic_new(args.output,report)
    except (OSError,ValueError,KeyError,TypeError) as exc:parser.exit(2,f'CVAT intake failed: {exc}\n')


if __name__=='__main__':main()
