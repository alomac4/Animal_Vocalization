"""Check local human annotation manifests without modifying or enrolling labels."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.annotations import validate_annotations
from scripts.evaluate_audio_visual_events import read_json, write_atomic_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        document, digest = read_json(args.annotations)
        report = validate_annotations(document)
        report['input_sha256'] = digest
        write_atomic_new(args.output, report)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f'Annotation validation failed: {exc}\n')


if __name__ == '__main__':
    main()
