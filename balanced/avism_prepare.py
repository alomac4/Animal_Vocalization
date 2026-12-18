"""Prepare one-second AVISM inputs. No inference or training labels."""
import csv
import json
from pathlib import Path
import subprocess
import wave

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / 'test_video'
WORK = ROOT / 'balanced/work'
RATE = 16000


def prepare():
    video, = TEST.glob('Dogs*.mp4')
    pcm = subprocess.check_output([
        str(ROOT / 'backend/tools/ffmpeg/ffmpeg.exe'), '-nostdin', '-v', 'error',
        '-i', str(video), '-map', '0:a:0', '-ac', '1', '-ar', str(RATE),
        '-f', 's16le', 'pipe:1'])
    with wave.open(str(WORK / 'test960/sound.wav'), 'rb') as baseline:
        if (baseline.getframerate(), baseline.getnchannels(), baseline.getsampwidth()) != (RATE, 1, 2):
            raise ValueError('Unexpected baseline PCM format')
        if baseline.readframes(baseline.getnframes()) != pcm:
            raise ValueError('Audio differs from comparison run')
    samples = np.frombuffer(pcm, dtype='<i2')
    padding = -len(samples) % RATE
    seconds = np.pad(samples, (0, padding)).reshape(-1, RATE)
    with (TEST / 'gated_scores.csv').open(encoding='utf-8-sig') as f:
        candidates = [(r['event'], float(r['seconds'])) for r in csv.DictReader(f)
                      if r['status'] == 'candidate']
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if abs(fps - 30000/1001) > .001:
        raise ValueError('Expected the original constant-rate test video')
    out = WORK / 'avism'
    data = out / 'datasets/test'
    audio = data / 'WAV'
    audio.mkdir(parents=True, exist_ok=True)
    rows = []
    frame = -1
    for start in range(0, len(seconds), 53):
        clip = f'dogs_{start:03}'
        folder = data / 'JPEGImages' / clip
        folder.mkdir(parents=True, exist_ok=True)
        chunk = seconds[start:start+53]
        # The reference extractor indexes stereo channels before averaging.
        stereo = np.repeat(chunk.reshape(-1, 1), 2, axis=1)
        with wave.open(str(audio / (clip + '.wav')), 'wb') as f:
            f.setparams((2, 2, RATE, 0, 'NONE', ''))
            f.writeframes(stereo.tobytes())
        for i in range(len(chunk)):
            t = start + i
            target = round((t + .5) * fps)
            while frame < target:
                if not cap.grab():
                    raise ValueError(f'Missing frame {target}')
                frame += 1
            ok, img = cap.retrieve()
            name = f'{i:05}.jpg'
            if not ok or not cv2.imwrite(str(folder / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise IOError(name)
            hits = [(e, s) for e, s in candidates if t <= s < t + 1]
            rows.append(dict(clip=clip, image=name, second=t, source_frame=frame,
                             frame_seconds=round(frame/fps, 5), count=len(hits),
                             candidate_ids=' '.join(e for e, s in hits),
                             peaks=' '.join(str(s) for e, s in hits)))
        with wave.open(str(audio / (clip + '.wav')), 'rb') as f:
            assert f.readframes(f.getnframes()) == stereo.tobytes()
        assert len(list(folder.glob('*.jpg'))) == len(chunk)
        for path in folder.glob('*.jpg'):
            assert cv2.imread(str(path)).shape == (720, 1280, 3)
    cap.release()
    assert sum(r['count'] for r in rows) == len(candidates)
    with (out / 'timeline.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    shared = [r for r in rows if r['count'] > 1]
    summary = dict(source=video.name, audio_stream=1, padding_samples=padding,
                   frames=len(rows), candidates=len(candidates), shared_seconds=len(shared),
                   candidates_in_shared_seconds=sum(r['count'] for r in shared),
                   occupied_seconds=sum(r['count'] > 0 for r in rows))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(summary)
    prepare_peaks(video, samples, candidates, fps, out / 'peaks')


def prepare_peaks(video, samples, candidates, fps, dest):
    """Keep independent overlapping windows out of the continuous sequence."""
    dest.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    frame = -1
    with (dest / 'windows.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['event', 'peak', 'source_frame', 'audio_start_sample', 'other_candidates'])
        for event, t in sorted(candidates, key=lambda item: item[1]):
            name = f'peak_{int(event):03}'
            start = round(t * RATE) - RATE // 2
            assert 0 <= start <= len(samples) - RATE
            window = samples[start:start + RATE]
            with wave.open(str(dest / (name + '.wav')), 'wb') as wav:
                wav.setparams((2, 2, RATE, 0, 'NONE', ''))
                wav.writeframes(np.repeat(window, 2).tobytes())
            while frame < round(t * fps):
                if not cap.grab():
                    raise ValueError(name)
                frame += 1
            ok, img = cap.retrieve()
            if not ok or not cv2.imwrite(str(dest / (name + '.jpg')), img):
                raise IOError(name)
            others = [e for e, s in candidates if e != event and
                      start <= round(s * RATE) < start + RATE]
            writer.writerow([event, t, frame, start, ' '.join(others)])
    cap.release()


if __name__ == '__main__':
    prepare()
