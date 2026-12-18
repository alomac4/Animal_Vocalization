"""Private per-job original-frame observations with separate track and display IDs."""
import hashlib
import json
import math
from pathlib import Path
import re
import uuid

VISUAL_NAME = 'bark.visual.jsonl'
MAX_BYTES = 16*1024*1024


def write_observations(spool, output, winners, *, source_sha256, frame_count, width, height,
                       depth_spool=None):
    try:
        from ..tracking import apply_track_breeds
    except ImportError:  # Existing visual worker is also executed as a script.
        from tracking import apply_track_breeds
    if not isinstance(source_sha256,str) or not re.fullmatch('[0-9a-f]{64}',source_sha256):
        raise ValueError('Missing visual source hash')
    output = Path(output)
    temporary = output.with_suffix('.partial')
    try:
        with Path(spool).open() as source, temporary.open('x') as handle:
            header = dict(schema_version='bark_visual_v1',source_sha256=source_sha256,
                          run_id=uuid.uuid4().hex,frame_count=frame_count,width=width,height=height)
            depths=Path(depth_spool).open() if depth_spool is not None else None
            if depths is not None:header['depth_method']='apple_depth_pro_bark_frames'
            handle.write(json.dumps(header)+'\n')
            count = 0
            try:
                for line in source:
                    record = json.loads(line)
                    if record['frame'] != count:
                        raise ValueError('Visual observation order changed')
                    depth_by_track={}
                    if depths is not None:
                        depth_row=json.loads(depths.readline())
                        if depth_row.get('frame')!=count or not isinstance(depth_row.get('depths'),list):
                            raise ValueError('Depth observation order changed')
                        for item in depth_row['depths']:
                            track=item.get('source_track_id');metres=item.get('metres')
                            if (type(track) is not int or track in depth_by_track or type(metres) not in (int,float)
                                    or not math.isfinite(metres) or not .1<=metres<=200):
                                raise ValueError('Invalid bark-frame depth observation')
                            depth_by_track[track]=float(metres)
                    observations = []
                    visible_tracks=set()
                    for detection in apply_track_breeds(record['detections'],winners):
                        breed = detection.get('breed');track=detection['source_track_id'];visible_tracks.add(track)
                        observation=dict(tracklet_id=f"track_{track}",dog_id=detection['track_id'],
                            box=list(detection['box']),breed=breed['name'] if breed else None)
                        if track in depth_by_track:observation['depth_metres']=depth_by_track[track]
                        observations.append(observation)
                    if set(depth_by_track)-visible_tracks:
                        raise ValueError('Depth observation uses unknown visual track')
                    handle.write(json.dumps(dict(frame_index=count,observations=observations))+'\n')
                    if handle.tell()>MAX_BYTES:
                        raise ValueError('Visual evidence exceeds budget')
                    count += 1
                if depths is not None and depths.readline():
                    raise ValueError('Extra depth observation frames')
            finally:
                if depths is not None:depths.close()
            if count != frame_count:
                raise ValueError('Visual frame count changed')
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def read_observations(path, inspected):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=MAX_BYTES:
        raise ValueError('Missing bounded visual evidence')
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    header,*frames = records
    if (header.get('schema_version')!='bark_visual_v1'
            or header.get('source_sha256')!=inspected['source_sha256']
            or header.get('frame_count')!=len(frames) or len(frames)!=inspected['video_frame_count']
            or not isinstance(header.get('run_id'),str) or not re.fullmatch('[0-9a-f]{32}',header['run_id'])):
        raise ValueError('Visual source/run/frame namespace mismatch')
    for dim in ('width','height'):
        if type(header.get(dim)) is not int or not 16<=header[dim]<=4096:
            raise ValueError('Invalid original dimensions')
    depth_method=header.get('depth_method')
    if depth_method not in (None,'apple_depth_pro_bark_frames'):
        raise ValueError('Invalid visual depth method')
    breeds = {}; track_dogs = {}
    for i, row in enumerate(frames):
        if row.get('frame_index')!=i or not isinstance(row.get('observations'),list) or len(row['observations'])>64:
            raise ValueError('Invalid original visual frame')
        seen = set()
        for obs in row['observations']:
            dog = obs.get('dog_id');track=obs.get('tracklet_id');box=obs.get('box')
            if type(dog) is not int or not 1<=dog<=10000 or dog in seen:
                raise ValueError('Invalid or simultaneously merged display dog')
            seen.add(dog)
            if not isinstance(track,str) or not re.fullmatch('track_[0-9]+',track):
                raise ValueError('Invalid source track namespace')
            if track_dogs.setdefault(track,dog)!=dog:
                raise ValueError('Source track changed final dog mapping')
            if (not isinstance(box,list) or len(box)!=4 or any(type(x) is not int for x in box)
                    or not 0<=box[0]<box[2]<=header['width'] or not 0<=box[1]<box[3]<=header['height']):
                raise ValueError('Original crop outside source geometry')
            breed=obs.get('breed')
            if breed is not None and (not isinstance(breed,str) or not 1<=len(breed)<=128):
                raise ValueError('Invalid visual voted breed')
            if dog in breeds and breeds[dog]!=breed:
                raise ValueError('Final voted breed changed within video')
            breeds[dog]=breed
            depth=obs.get('depth_metres')
            if depth is not None and (depth_method!='apple_depth_pro_bark_frames'
                    or type(depth) not in (int,float) or not math.isfinite(depth) or not .1<=depth<=200):
                raise ValueError('Invalid private bark-frame depth')
    return header,frames,breeds,hashlib.sha256(raw).hexdigest()
