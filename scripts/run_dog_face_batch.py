"""Run bounded noncommercial DogFLW crops in one isolated existing TF worker."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.dog_face import run_batch
from scripts.evaluate_audio_visual_events import read_json,write_atomic_new


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--models',type=Path,required=True)
    parser.add_argument('--tensorflow-python',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        if args.output.exists(): raise ValueError('Output already exists')
        manifest,digest=read_json(args.manifest)
        report=run_batch(manifest,args.models,args.tensorflow_python)
        report['manifest_sha256']=digest
        write_atomic_new(args.output,report)
        print('Bounded dog-face predictions saved; anatomical/source labels remain unverified.')
    except (OSError,ValueError,RuntimeError,TimeoutError) as exc:
        parser.exit(2,f'Dog-face batch failed: {exc}\n')


if __name__=='__main__':main()
