"""Bounded Zenodo session extraction and fixed pretrained bark/pant diagnostic.

No training, visual attribution, per-event offset search or threshold fitting.
"""
import argparse
import collections
import csv
import hashlib
from fractions import Fraction
import io
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.baselines import Baseline
from backend.audio_visual.dog_bark import dog_bark_hierarchy

SESSIONS = {'P-03-S-P_1':'development', 'P-13-S-P_1':'diagnostic_heldout',
            'P-11-S-P_1':'diagnostic_heldout', 'P-04-S-P_1':'development_control',
            'P-15-S-P_1':'diagnostic_heldout_control', 'P-08-S-P_1':'mapping_control'}

class RangeReader:
    def __init__(self, url, size, cap=60_000_000):
        self.url,self.size,self.cap,self.used=url,size,cap,0
    def read(self, start, length):
        if start<0 or length<1 or start+length>self.size or self.used+length>self.cap:
            raise ValueError('Range exceeds fixed network/source budget')
        request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{start+length-1}', 'Accept-Encoding':'identity'})
        with urllib.request.urlopen(request,timeout=45) as response:
            if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{start+length-1}/{self.size}':
                raise ValueError('Server did not honor exact byte range')
            data=response.read(length+1)
        self.used+=len(data)
        if len(data)!=length:raise ValueError('Wrong range response size')
        return data

def directory(reader):
    tail=reader.read(reader.size-min(65557,reader.size),min(65557,reader.size))
    e=tail.rfind(b'PK\x05\x06')
    if e<0:raise ValueError('No ordinary ZIP end record')
    end=struct.unpack_from('<4s4H2IH',tail,e)
    if end[1] or end[2] or end[3]!=end[4] or end[5]>2_000_000:raise ValueError('Unsupported ZIP directory')
    data=reader.read(end[6],end[5]);i=0;out={}
    for _ in range(end[4]):
        h=struct.unpack_from('<4s6H3I5H2I',data,i)
        if h[0]!=b'PK\x01\x02':raise ValueError('Invalid directory')
        name=data[i+46:i+46+h[10]].decode('utf-8')
        out[name]={'flags':h[3],'method':h[4],'crc':h[7],'compressed':h[8],'size':h[9],'offset':h[16]}
        i+=46+h[10]+h[11]+h[12]
    if i!=len(data):raise ValueError('Directory trailing bytes')
    return out

def extract(reader, name, entry, target):
    if entry['flags']&1 or entry['size']>100_000_000 or entry['compressed']>30_000_000:raise ValueError('Unsupported/oversized ZIP member')
    if target.exists():data=target.read_bytes()
    else:
        h=reader.read(entry['offset'],30);parts=struct.unpack('<4s5H3I2H',h)
        if parts[0]!=b'PK\x03\x04' or parts[3]!=entry['method']:raise ValueError('Local header mismatch')
        names=reader.read(entry['offset']+30,parts[-2]+parts[-1])
        if names[:parts[-2]].decode('utf-8')!=name:raise ValueError('Local filename mismatch')
        payload=reader.read(entry['offset']+30+len(names),entry['compressed'])
        if entry['method']==8:
            decoder=zlib.decompressobj(-15);data=decoder.decompress(payload,entry['size']+1)
            if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:raise ValueError('Invalid bounded deflate member')
        elif entry['method']==0:data=payload
        else:raise ValueError('Unsupported compression')
        if len(data)!=entry['size'] or zlib.crc32(data)&0xffffffff!=entry['crc']:raise ValueError('ZIP size/CRC mismatch')
        target.write_bytes(data)
    if len(data)!=entry['size'] or zlib.crc32(data)&0xffffffff!=entry['crc']:raise ValueError('Cached ZIP member mismatch')
    return hashlib.sha256(data).hexdigest()

def annotations(path):
    result={}
    if path.stat().st_size>2_000_000:raise ValueError('Annotation archive exceeds budget')
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist())>500 or sum(x.file_size for x in archive.infolist())>16_000_000:raise ValueError('Annotation expansion exceeds budget')
        for name in archive.namelist():
            if name.startswith('__MACOSX') or '/SecondLayer/' not in name or not name.endswith('.Table'):continue
            if archive.getinfo(name).file_size>1_000_000:raise ValueError('Annotation table exceeds budget')
            key=Path(name).name.split('.Table')[0]
            events=[]
            for row in csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig')),delimiter='\t'):
                a,b=float(row['tmin']),float(row['tmax'])
                if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b):raise ValueError('Invalid annotation interval')
                events.append({'start':a,'end':b,'tier':row['tier'],'label':row['text'].strip()})
            result[key]=events
    return result

def clock_seconds(value):
    """Parse existing native rational clock strings without decimal guessing."""
    return float(Fraction(value))

def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))

def union_intervals(intervals):
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    return merged

def support_diagnostic(scores, barks):
    proposals=union_intervals((w['start'],w['end']) for w in scores if w['bark_candidate'])
    references=union_intervals((e['start'],e['end']) for e in barks)
    intersect=sum(overlap(a,b,c,d) for a,b in proposals for c,d in references)
    return {'candidate_support_seconds':sum(b-a for a,b in proposals),
            'reference_bark_yelp_support_seconds':sum(b-a for a,b in references),
            'intersect_support_seconds':intersect,
            'candidate_support_outside_reference_seconds':sum(b-a for a,b in proposals)-intersect,
            'reference_support_without_candidate_seconds':sum(b-a for a,b in references)-intersect,
            'candidate_intervals':proposals,
            'convention':'union of coarse one-second window supports; no calibrated boundary claim'}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--extract-only',action='store_true');args=parser.parse_args()
    root=args.root;record=json.loads((root/'record.json').read_text());item=next(f for f in record['files'] if f['key']=='03 Play session recordings.zip');reader=RangeReader(item['links']['self'],item['size']);entries=directory(reader)
    refs=annotations(root/'04 Annotations.zip');acquisition=[]
    for session,split in SESSIONS.items():
        names=[n for n in entries if n.endswith('/'+session+'.wav') and not n.startswith('__MACOSX')]
        if len(names)!=1:raise ValueError('Unique session missing')
        target=root/(session+'.wav');digest=extract(reader,names[0],entries[names[0]],target)
        acquisition.append({'session':session,'participant':session[2:4],'split':split,'member':names[0],'sha256':digest,'zip_entry':entries[names[0]]})
        print('Verified',session,flush=True)
    (root/'audio-acquisition.json').write_text(json.dumps({'network_bytes_this_run':reader.used,'network_cap':reader.cap,'sessions':acquisition,'archive_md5_not_verified':'partial archive; individual member CRC verified'},indent=2))
    if args.extract_only:return
    config=json.loads(Path('configs/audio_visual.m1.panns.json').read_text());classifier=Baseline(config);results=[]
    for acquired in acquisition:
        session=acquired['session'];start=time.perf_counter();pcm=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',str(root/(session+'.wav')),'-map','0:a:0','-ac','1','-ar','32000','-f','f32le','-'])
        windows=classifier.score(pcm)
        import numpy as np
        np.savez_compressed(root/(session+'-raw-pretrained.npz'), scores=np.asarray([w['scores'] for w in windows],dtype=np.float32), starts=np.asarray([clock_seconds(w['start_seconds']) for w in windows]), ends=np.asarray([clock_seconds(w['end_seconds']) for w in windows]))
        (root/'raw-score-provenance.json').write_text(json.dumps({'config':config,'classes':classifier.classes,'classmap_sha256':hashlib.sha256(Path('backend/audio_visual/vendor/panns/class_labels_indices.csv').read_bytes()).hexdigest()},indent=2))
        events=refs[session];scores=[]
        for w in windows:
            a,b=clock_seconds(w['start_seconds']),clock_seconds(w['end_seconds']);h=dog_bark_hierarchy(w['scores'],classifier.classes)
            scores.append({'start':a,'end':b,'bark_score':h['dog_call_evidence']['bark'],'bark_candidate':h['bark_candidate'],'bark_yelp_overlap_seconds':sum(overlap(a,b,e['start'],e['end']) for e in events if e['label']=='Bark/yelp' and e['tier']=='calls'),'pant_overlap_seconds':sum(overlap(a,b,e['start'],e['end']) for e in events if e['label']=='Pant' and e['tier']=='calls')})
        barks=[e for e in events if e['label']=='Bark/yelp' and e['tier']=='calls'];pants=[e for e in events if e['label']=='Pant' and e['tier']=='calls']
        hit=lambda e:any(w['bark_candidate'] and overlap(e['start'],e['end'],w['start'],w['end'])>0 for w in scores)
        summary={'bark_yelp_events':len(barks),'bark_yelp_events_overlapped_by_candidate':sum(hit(e) for e in barks),'pant_events':len(pants),'pant_events_overlapped_by_candidate':sum(hit(e) for e in pants),'candidate_windows':sum(w['bark_candidate'] for w in scores),'candidate_windows_without_bark_yelp_overlap':sum(w['bark_candidate'] and not w['bark_yelp_overlap_seconds'] for w in scores),'all_windows':len(scores),'support_diagnostic':support_diagnostic(scores,barks)}
        result={**acquired,'duration_seconds':len(pcm)/4/32000,'summary':summary,'wall_seconds':time.perf_counter()-start,'windows':scores};results.append(result)
        (root/(session+'-pretrained.json')).write_text(json.dumps(result,indent=2));print(session,summary,flush=True)
    report={'record_id':23806945,'model_config':config,'policy':'fixed existing hierarchy route0.2 bark0.3, no tuning','metric':'event overlap diagnostic only; not collar-based eventF1; merged Bark/yelp not bark-only','participant_split_frozen_before_scores':SESSIONS,'sessions':results,'training_started':False,'source_attribution_evaluated':False}
    (root/'pretrained-audio-baseline.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
