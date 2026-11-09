"""Freeze sparse keyframes before evaluating mouth/audio correlations."""
import argparse
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.contracts import integer
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new


def select_crops(crops, first_frame, stride=6):
    integer(first_frame,'first original frame');integer(stride,'localization stride',1)
    if stride>30 or not isinstance(crops,list) or len(crops)>256:
        raise ValueError('Sparse selection budget exceeded')
    firsts={};seen=set();previous=first_frame
    for row in crops:
        index=row['original_frame_index'];integer(index,'original frame index')
        if index<previous or index<first_frame or row['crop_id'] in seen:
            raise ValueError('Expected chronological distinct original observations')
        previous=index;seen.add(row['crop_id']);firsts.setdefault(row['tracklet_id'],index)
    return [row for row in crops if row['original_frame_index']==firsts[row['tracklet_id']]
            or (row['original_frame_index']-first_frame)%stride==0]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--pilot',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--stride',type=int,default=6)
    args=parser.parse_args()
    try:
        if args.output.exists():raise ValueError('Output directory must be new')
        prep,ph=read_json(args.pilot/'preparation.json');crops=[];hashes=[]
        for path in prep['face_batch_manifests']:
            path=Path(path)
            if path.parent.resolve()!=args.pilot.resolve():raise ValueError('Face manifest escapes original pilot')
            data,digest=read_json(path);crops.extend(data['crops']);hashes.append(digest)
        selected=select_crops(crops,prep['original_first_frame_index'],args.stride)
        if len(selected)>128:raise ValueError('Sparse face batch exceeds128crops')
        args.output.mkdir()
        write_atomic_new(args.output/'face_batch_00.json',{'schema_version':'1.0','purpose':'noncommercial_research',
            'source_sha256':prep['source_sha256'],'crops':selected})
        write_atomic_new(args.output/'selection.json',{'method':'every6originalframes_plus_first_observation_of_each_temporary_track' if args.stride==6 else 'fixed_stride_plus_first_track_observation',
            'original_first_frame_index':prep['original_first_frame_index'],'stride':args.stride,
            'selected_crops':len(selected),'original_crops':len(crops),'no_audio_correlation_selection':True,
            'preparation_sha256':ph,'source_manifest_sha256':hashes})
    except (OSError,ValueError,KeyError,TypeError) as exc:parser.exit(2,f'Sparse selection failed: {exc}\n')


if __name__=='__main__':main()
