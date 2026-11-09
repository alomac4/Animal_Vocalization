"""Compare legacy HSV and a frozen generic encoder on labeled original crop examples."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.audio_visual.export import write_json_new
from backend.audio_visual.retrieval import rank_retrieval
from backend.audio_visual.visual_embeddings import FrozenCropEncoder, cosine_similarity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError('Output already exists')
        if args.manifest.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('Manifest exceeds budget')
        manifest = json.loads(args.manifest.read_text())
        records = manifest['records']
        if not isinstance(records, list) or not 1 <= len(records) <= 256:
            raise ValueError('Crop pilot is limited to 256 explicit examples')
        if any(r['label_source'] not in ('dataset_identity', 'human_verified') or r['role'] not in ('gallery', 'query') for r in records):
            raise ValueError('Only trusted identity references with explicit retrieval roles are permitted')
        if args.dry_run:
            print(json.dumps({'examples': len(records), 'dataset': manifest['dataset'], 'dry_run': True}))
            return
        started = time.monotonic()
        import numpy as np
        from PIL import Image
        from backend.worker import crop_appearance
        from backend.tracking import appearance_distance
        config = json.loads(args.config.read_text())
        encoder = FrozenCropEncoder(config)
        rows = []
        for offset in range(0, len(records), 8):
            batch = records[offset:offset+8]
            images = []
            for record in batch:
                path = Path(record['source'])
                if not path.is_file() or path.stat().st_size > 4*1024*1024:
                    raise ValueError('Expected bounded crop files')
                if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                    raise ValueError('Crop hash mismatch')
                with Image.open(path) as image:
                    if image.width * image.height > 16*1024*1024:
                        raise ValueError('Crop dimensions exceed budget')
                    images.append(image.convert('RGB'))
            embeddings = encoder.encode(images)
            for record, image, embedding in zip(batch, images, embeddings):
                rows.append({'item_id': record['image'], 'identity_id': record['identity_id'],
                             'content_sha256': embedding.pixel_sha256, 'role': record['role'],
                             'embedding': embedding,
                             'legacy': crop_appearance(np.asarray(image)[:, :, ::-1].copy())})
        gallery, queries = ([r for r in rows if r['role'] == role] for role in ('gallery', 'query'))
        legacy = rank_retrieval(gallery, queries, lambda q, g: 1 - appearance_distance(q['legacy'], g['legacy']))
        neural = rank_retrieval(gallery, queries, lambda q, g: cosine_similarity(q['embedding'], g['embedding']))
        report = {'schema_version': '1.0', 'dataset': manifest['dataset'],
                  'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  'source_scope': manifest['source_scope'], 'selection': manifest['selection'],
                  'encoder_version': encoder.encoder_version,
                  'legacy_hsv': legacy, 'generic_encoder': neural, 'wall_seconds': time.monotonic()-started,
                  'automatic_enrollment_enabled': False,
                  'limitations': ['Same-video halves are not independent recording sessions.',
                                  'Generic visual embedding is not trained animal ReID.',
                                  'This crop-only comparison does not measure detector/tracker IDF1 or HOTA.',
                                  'No result is permission to enroll persistent household profiles.']}
        write_json_new(args.output, report)
        print(json.dumps({'legacy_rank1': legacy['rank_1'], 'generic_rank1': neural['rank_1'],
                          'queries': neural['scored_known_queries'], 'wall_seconds': report['wall_seconds']}))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f'Retrieval benchmark failed ({type(exc).__name__}); no accepted report.\n')


if __name__ == '__main__':
    main()
