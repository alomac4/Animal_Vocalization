"""Offline DogSpeak breed training. No serving imports or size proxy labels.

Use prepare with the existing CPU interpreter, then train with isolated CUDA Torch.
Dataset: CC BY-NC-SA 4.0; explicit owner acquisition approval recorded in status.
"""
import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import math
import random
import threading
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from datetime import datetime, timezone

REVISION = '34c9047dcff6744700ce772d6acb313884ba8b14'
BASE = f'https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset/resolve/{REVISION}/'


def canonical_dog(value):
    if not re.fullmatch(r'dog_\d+[ab]?', value):
        raise ValueError('Invalid dog ID')
    return re.sub(r'[ab]$', '', value)


def make_split(rows, seed=20261108, per_dog=40):
    if per_dog is not None and per_dog < 1:
        raise ValueError('per_dog must be positive')
    dogs = collections.defaultdict(list)
    for row in rows:
        if Path(row['filename']).name != row['filename'] or not row['filename'].endswith('.wav'):
            raise ValueError('Unsafe filename')
        dogs[canonical_dog(row['dog_id'])].append(row)
    breeds = collections.defaultdict(list)
    for dog, clips in sorted(dogs.items()):
        labels = {c['breed'] for c in clips}
        if len(labels) != 1:
            raise ValueError('Conflicting breed for dog')
        breeds[next(iter(labels))].append(dog)
    rng = random.Random(seed)
    assignments = {}
    for breed, ids in sorted(breeds.items()):
        rng.shuffle(ids)
        n = max(1, round(len(ids) * .2))
        if len(ids) < 5:
            raise ValueError('Insufficient dogs for three splits')
        for i, dog in enumerate(ids):
            assignments[dog] = 'test' if i < n else 'validation' if i < 2*n else 'train'
    selected = []
    for dog, clips in sorted(dogs.items()):
        clips = sorted(clips, key=lambda r: r['filename'])
        rng.shuffle(clips)
        for row in clips[:per_dog]:
            selected.append(dict(row, canonical_dog_id=dog, split=assignments[dog]))
    return selected


def read_inventory(root):
    """Pinned public inventory supplies real paths, lengths and LFS SHA-256."""
    cache = root / 'upstream_inventory.json'
    if cache.exists():
        return json.loads(cache.read_text())
    url = f'https://huggingface.co/api/datasets/ArlingtonCL2/DogSpeak_Dataset/tree/{REVISION}?recursive=true&limit=1000'
    inventory = {}
    page = 0
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            listing = json.load(response)
            link = response.headers.get('Link', '')
        for item in listing:
            if item['type'] == 'file' and item['path'].endswith('.wav'):
                filename = Path(item['path']).name
                if filename in inventory:
                    raise ValueError('Ambiguous duplicate filename in upstream inventory')
                inventory[filename] = dict(path=item['path'], size=item['size'],
                                           sha256=item.get('lfs', {}).get('oid'))
        match = re.search(r'<([^>]+)>; rel="next"', link)
        url = match.group(1) if match else None
        if url and not url.startswith('https://huggingface.co/'):
            raise ValueError('Unexpected pagination host')
        page += 1
        if page % 10 == 0:
            print(f'inventory pages={page} audio_files={len(inventory)}', flush=True)
    cache.write_text(json.dumps(inventory) + '\n')
    return inventory


def checked_bytes(data, entry):
    if len(data) != entry['size'] or len(data) > 8*1024*1024:
        raise ValueError('Clip size differs from pinned upstream inventory')
    digest = hashlib.sha256(data).hexdigest()
    if not entry.get('sha256') or digest != entry['sha256']:
        raise ValueError('Clip hash differs from pinned upstream LFS SHA-256')
    return digest


def bounded_results(function, rows, workers):
    """Bound queued waveforms even when one HTTP request stalls."""
    source = iter(enumerate(rows))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for _ in range(workers*2):
            item = next(source, None)
            if item is not None:
                pending.add(pool.submit(function, item))
        while pending:
            ready, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in ready:
                yield future.result()
                item = next(source, None)
                if item is not None:
                    pending.add(pool.submit(function, item))


def prepare(root, per_dog, audio_root=None, workers=12, lfs_batch=False):
    import numpy as np
    import requests
    import soundfile as sf
    from scipy.signal import resample_poly
    if workers < 1 or workers > 64:
        raise ValueError('Download workers must be between 1 and 64')
    root.mkdir(parents=True, exist_ok=True)
    if (root/'manifest.json').exists():
        raise ValueError('Completed preparation exists; choose a separate run root')
    metadata = root / 'metadata.csv'
    if not metadata.exists():
        metadata.write_bytes(urllib.request.urlopen(BASE+'metadata.csv', timeout=60).read())
    with metadata.open() as stream:
        rows = make_split(list(csv.DictReader(stream)), per_dog=per_dog)
    inventory = read_inventory(root)
    if any(r['filename'] not in inventory for r in rows):
        raise ValueError('Metadata contains audio absent from pinned upstream inventory')
    selected_clips = len(rows)
    unusable = [dict(r, reason='upstream_zero_byte_audio') for r in rows if inventory[r['filename']]['size'] == 0]
    rows = [r for r in rows if inventory[r['filename']]['size'] > 0]
    if any(not inventory[r['filename']]['sha256'] for r in rows):
        raise ValueError('Nonempty upstream audio has no LFS integrity hash')
    (root/'excluded_unusable.json').write_text(json.dumps(unusable,indent=2)+'\n')
    print(json.dumps({'selected': len(rows), 'download_bytes': sum(inventory[r['filename']]['size'] for r in rows),
                      'inventory_audio_files': len(inventory), 'workers': workers}), flush=True)
    wavroot = audio_root or root/'audio'
    wavroot.mkdir(parents=True, exist_ok=True)
    actions = {}
    if lfs_batch:
        # Public Git LFS batch API avoids a resolver round trip for each tiny WAV.
        # Signed download links remain in RAM only and are never logged/exported.
        missing = {inventory[r['filename']]['sha256']: inventory[r['filename']]
                   for r in rows if not (wavroot/r['filename']).exists()}
        entries = list(missing.values())
        with requests.Session() as session:
            for start in range(0, len(entries), 512):
                objects = [dict(oid=e['sha256'], size=e['size']) for e in entries[start:start+512]]
                for attempt in range(10):
                    try:
                        response = requests.post(
                            'https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset.git/info/lfs/objects/batch',
                            json=dict(operation='download', transfers=['basic'], objects=objects),
                            headers={'Accept':'application/vnd.git-lfs+json'}, timeout=60)
                        response.raise_for_status()
                        break
                    except requests.RequestException as exc:
                        if attempt == 9:
                            raise RuntimeError('Public LFS batch request failed: '+type(exc).__name__) from None
                        print(f'retrying public LFS batch at {start}: {type(exc).__name__}',flush=True)
                        time.sleep(min(60,2**attempt))
                for item in response.json()['objects']:
                    action = item.get('actions', {}).get('download')
                    if not action:
                        raise ValueError('Missing public LFS download action')
                    actions[item['oid']] = action
                if start % 5120 == 0:
                    print(f'public LFS actions {min(start+512,len(entries))}/{len(entries)}', flush=True)
    # One preallocated disk array avoids holding all decoded waveforms in RAM or
    # making another full-size copy while removing duplicate rows.
    scratch = root/'waveforms.partial.npy'
    waves = np.lib.format.open_memmap(scratch, mode='w+', dtype='float32', shape=(len(rows),32000))
    local = threading.local()
    def acquire(item):
        index, row = item
        dest = wavroot / row['filename']
        entry = inventory[row['filename']]
        if not hasattr(local, 'session'):
            local.session = requests.Session()
        if dest.exists():
            data = dest.read_bytes()
            digest = checked_bytes(data, entry)
        else:
            action = actions.get(entry['sha256'])
            url = action['href'] if action else BASE + urllib.parse.quote(entry['path'], safe='/')
            headers = action.get('header', {}) if action else {}
            for attempt in range(10):
                try:
                    with local.session.get(url, headers=headers, timeout=(20,90), stream=True) as response:
                        if response.status_code in (429,500,502,503,504):
                            delay = min(120, float(response.headers.get('Retry-After', 2**attempt)))
                            time.sleep(delay)
                            continue
                        response.raise_for_status()
                        chunks = []
                        received = 0
                        for chunk in response.iter_content(chunk_size=65536):
                            received += len(chunk)
                            if received > 8*1024*1024:
                                raise ValueError('Oversized download')
                            chunks.append(chunk)
                        data = b''.join(chunks)
                    digest = checked_bytes(data, entry)
                    temp = dest.with_suffix('.part')
                    temp.write_bytes(data)
                    temp.replace(dest)
                    break
                except (requests.RequestException, OSError, ValueError) as exc:
                    if attempt == 0:
                        print(f'retrying {row["filename"]}: {type(exc).__name__}', flush=True)
                    if attempt == 9:
                        raise RuntimeError('Download failed for '+row['filename']+': '+type(exc).__name__) from None
                    time.sleep(min(60, 2**attempt))
            else:
                raise RuntimeError('Download retry budget exhausted for '+row['filename'])
        audio, sr = sf.read(dest, dtype='float32', always_2d=True)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError('Invalid audio')
        mono = audio.mean(axis=1)
        pcmhash = hashlib.sha256(mono.tobytes()+str(sr).encode()).hexdigest()
        g = math.gcd(sr, 16000)
        mono = resample_poly(mono, 16000//g, sr//g).astype('float32')
        start = max(0, (len(mono)-32000)//2)
        view = np.zeros(32000, dtype='float32')
        part = mono[start:start+32000]
        view[:len(part)] = part
        record = dict(row, waveform_index=index, remote_path=entry['path'], sha256=digest,
                      decoded_sha256=pcmhash, original_rate=sr, original_frames=len(audio),
                      model_crop_start_sample=start, model_rate=16000, truncated=len(mono)>32000)
        return index, record, view
    completed = [None]*len(rows)
    began = time.monotonic()
    for count, (index, record, view) in enumerate(bounded_results(acquire, rows, workers),1):
        waves[index] = view
        completed[index] = record
        if count % 500 == 0 or count == len(rows):
            elapsed = time.monotonic()-began
            rate = count/max(.001, elapsed)
            print(f'download/decode {count}/{len(rows)} clips_per_sec={rate:.1f} remaining_min={(len(rows)-count)/rate/60:.1f}', flush=True)
    counts = collections.Counter(r['decoded_sha256'] for r in completed)
    unique = [r for r in completed if counts[r['decoded_sha256']] == 1]
    waves.flush()
    del waves
    scratch.replace(root/'waveforms.npy')
    manifest = dict(revision=REVISION, license='CC-BY-NC-SA-4.0', seed=20261108,
                    per_dog=per_dog, all_clips=per_dog is None, size_labels=False,
                    selected_clips=selected_clips, nonempty_clips=len(rows), excluded_unusable_clips=len(unusable),
                    available_audio_files=len(inventory),
                    excluded_duplicate_clips=len(completed)-len(unique),
                    audio_root=str(wavroot), preparation_seconds=time.monotonic()-began,
                    metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(), rows=unique)
    (root/'excluded_duplicates.json').write_text(json.dumps([r for r in completed if counts[r['decoded_sha256']] > 1],indent=2)+'\n')
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({'ready':len(unique), 'splits':dict(collections.Counter(r['split'] for r in unique))}),flush=True)


def train(root, epochs, max_minutes):
    import numpy as np
    import torch
    from torch import nn
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; refusing CPU fallback')
    if epochs != 100:
        raise ValueError('Owner requested exactly 100 epochs')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.manual_seed(20261108)
    np.random.seed(20261108)
    torch.backends.cudnn.benchmark = False
    manifest = json.loads((root/'manifest.json').read_text())
    rows = manifest['rows']
    breeds = sorted({r['breed'] for r in rows})
    labels = torch.tensor([breeds.index(r['breed']) for r in rows], device='cuda')
    waveforms = np.load(root/'waveforms.npy', mmap_mode='r')
    # Log mel frontend on GPU; no new audio framework or pretrained acquisition.
    nfft, nmel, sr = 512, 64, 16000
    hz_to_mel = lambda f: 2595*np.log10(1+f/700)
    points = 700*(10**(np.linspace(hz_to_mel(50),hz_to_mel(7600),nmel+2)/2595)-1)
    freq = np.linspace(0,sr/2,nfft//2+1)
    bank = np.stack([np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b))) for a,b,c in zip(points[:-2],points[1:-1],points[2:])])
    bank = torch.tensor(bank,dtype=torch.float32,device='cuda')
    window = torch.hann_window(nfft,device='cuda')
    feature_path = root/'features.partial.npy'
    features = np.lib.format.open_memmap(feature_path, mode='w+', dtype='float32', shape=(len(rows),1,64,201))
    for start in range(0,len(rows),128):
        wave_ids = [r.get('waveform_index', i) for i,r in enumerate(rows[start:start+128], start)]
        x = torch.tensor(np.array(waveforms[wave_ids]),device='cuda')
        spec = torch.stft(x,nfft,hop_length=160,window=window,return_complex=True).abs().square()
        feat = (bank@spec).clamp_min(1e-8).log()
        feat = (feat-feat.mean((1,2),keepdim=True))/feat.std((1,2),keepdim=True).clamp_min(1e-5)
        features[start:start+len(x)] = feat[:,None].cpu().numpy()
        if start % 8192 == 0:
            print(f'GPU log-mel cache {min(start+128,len(rows))}/{len(rows)}', flush=True)
    features.flush()
    del features
    feature_path.replace(root/'features.npy')
    features = np.load(root/'features.npy', mmap_mode='r')
    def batch(ids):
        # Disk-backed CPU feature cache; only each minibatch occupies GPU memory.
        return torch.from_numpy(np.array(features[ids.cpu().numpy()])).to('cuda')
    indices = {s:torch.tensor([i for i,r in enumerate(rows) if r['split']==s],device='cuda') for s in ('train','validation','test')}
    model = nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.AdaptiveAvgPool2d((4,1)),
        nn.Flatten(),nn.Dropout(.3),nn.Linear(256,len(breeds))).cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    counts = torch.bincount(labels[indices['train']],minlength=len(breeds)).float()
    criterion = nn.CrossEntropyLoss(weight=counts.sum()/(len(breeds)*counts))
    def evaluate(split):
        model.eval()
        cm = torch.zeros((len(breeds),len(breeds)),dtype=torch.long,device='cuda')
        with torch.no_grad():
            for ids in indices[split].split(128):
                pred=model(batch(ids)).argmax(1)
                cm += torch.bincount(labels[ids]*len(breeds)+pred,minlength=len(breeds)**2).reshape(len(breeds),len(breeds))
        c=cm.cpu().numpy()
        f1=2*np.diag(c)/np.maximum(1,c.sum(0)+c.sum(1))
        return dict(accuracy=float(np.trace(c)/c.sum()), macro_f1=float(f1.mean()),
                    balanced_accuracy=float((np.diag(c)/np.maximum(1,c.sum(1))).mean()),
                    confusion=c.tolist())
    baseline = {s:float((labels[indices[s]]==counts.argmax()).float().mean()) for s in ('train','validation')}
    print(json.dumps({'gpu':torch.cuda.get_device_name(), 'clips':len(rows),'breeds':breeds,'majority_accuracy':baseline,'features_shape':list(features.shape)}),flush=True)
    best=-1
    started_at_utc = datetime.now(timezone.utc).isoformat()
    (root/'training_script.py').write_bytes(Path(__file__).read_bytes())
    began=time.monotonic()
    history=[]
    print('CUDA frontend and model ready; starting 100-epoch timing', flush=True)
    for epoch in range(1,epochs+1):
        if time.monotonic()-began > max_minutes*60:
            raise RuntimeError('GPU experiment time budget exceeded; partial checkpoints retained')
        tick=time.monotonic(); model.train(); total=0.
        shuffled=indices['train'][torch.randperm(len(indices['train']),device='cuda')]
        for ids in shuffled.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(batch(ids)),labels[ids]); loss.backward(); optimizer.step()
            total+=float(loss.detach())*len(ids)
        validation=evaluate('validation')
        if validation['macro_f1']>best:
            best=validation['macro_f1']
            torch.save({'state_dict':model.state_dict(),'breeds':breeds,'epoch':epoch,
                        'manifest_sha256':hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()},root/'best.pt')
        torch.cuda.synchronize()
        elapsed=time.monotonic()-tick
        record=dict(epoch=epoch,loss=total/len(shuffled),validation=validation,seconds=elapsed,
                    remaining_minutes=(epochs-epoch)*(time.monotonic()-began)/epoch/60)
        history.append(record)
        (root/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(f'epoch {epoch:03d}/{epochs} loss={record["loss"]:.4f} val_macro_f1={validation["macro_f1"]:.4f} val_accuracy={validation["accuracy"]:.4f} seconds={elapsed:.2f} remaining_min={record["remaining_minutes"]:.1f}',flush=True)
    checkpoint=torch.load(root/'best.pt',weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    baseline['test'] = float((labels[indices['test']]==counts.argmax()).float().mean())
    result=dict(test=evaluate('test'),best_epoch=checkpoint['epoch'],best_validation_macro_f1=best,
                training_seconds=time.monotonic()-began,majority_accuracy=baseline,
                gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),size_head_trained=False,
                protocol='dog-disjoint; source/session grouping unavailable; expanded test overlaps previously inspected pilot; no blinded or calibration claim',
                all_clips=manifest.get('all_clips',False), retained_clips=len(rows),
                started_at_utc=started_at_utc, completed_at_utc=datetime.now(timezone.utc).isoformat())
    (root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','train'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--per-dog',type=int,default=40)
    p.add_argument('--all-clips',action='store_true',help='Use every metadata clip, with duplicate exclusion and held-out dog splits')
    p.add_argument('--audio-root',type=Path,help='Reuse a shared verified raw audio cache')
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--lfs-batch',action='store_true',help='Use public LFS batch download actions, held only in memory')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--max-minutes',type=float,default=30)
    a=p.parse_args()
    if a.stage=='prepare': prepare(a.root,None if a.all_clips else a.per_dog,a.audio_root,a.workers,a.lfs_batch)
    else: train(a.root,a.epochs,a.max_minutes)
