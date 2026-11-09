import unittest
from scripts.train_uta_audio_breed import canonical_dog, make_split


class DogSpeakSplitTests(unittest.TestCase):
    def rows(self):
        return [dict(filename=f'{j}_breed{b}_M_dog_{b*10+d}.wav',
                     breed=f'breed{b}', dog_id=f'dog_{b*10+d}', sex='male')
                for b in range(2) for d in range(1, 8) for j in range(4)]

    def test_individual_disjoint_and_each_breed_represented(self):
        result = make_split(self.rows(), per_dog=2)
        seen = {}
        for row in result:
            dog = row['canonical_dog_id']
            self.assertEqual(seen.setdefault(dog, row['split']), row['split'])
        self.assertEqual(len(result), 28)
        for split in ('train', 'validation', 'test'):
            self.assertEqual({r['breed'] for r in result if r['split'] == split}, {'breed0', 'breed1'})
        self.assertEqual(result, make_split(list(reversed(self.rows())), per_dog=2))

    def test_partitioned_dog_is_same_individual(self):
        self.assertEqual(canonical_dog('dog_7a'), canonical_dog('dog_7b'))
        rows = self.rows()
        rows.extend([dict(filename=f'{j}_breed0_M_dog_7b.wav', breed='breed0',
                          dog_id='dog_7b', sex='male') for j in range(2)])
        result = make_split(rows)
        self.assertEqual(len({r['split'] for r in result if r['canonical_dog_id']=='dog_7'}),1)

    def test_conflicting_breed_rejected(self):
        rows = self.rows()
        rows.append(dict(filename='extra.wav', breed='wrong', dog_id='dog_1', sex='male'))
        with self.assertRaises(ValueError):
            make_split(rows)

    def test_invalid_paths_and_small_groups_rejected(self):
        rows = self.rows()
        rows[0]['filename'] = '../outside.wav'
        with self.assertRaises(ValueError): make_split(rows)
        with self.assertRaises(ValueError): make_split(self.rows()[:4])
        with self.assertRaises(ValueError): make_split(self.rows(), per_dog=0)
        with self.assertRaises(ValueError): canonical_dog('../../dog_7')


class FullDatasetTests(unittest.TestCase):
    def test_all_clips_preserve_pilot_dog_split(self):
        rows = DogSpeakSplitTests().rows()
        full = make_split(rows, per_dog=None)
        pilot = make_split(rows, per_dog=2)
        self.assertEqual(len(full), len(rows))
        assignments = {r['canonical_dog_id']: r['split'] for r in full}
        for row in pilot:
            self.assertEqual(row['split'], assignments[row['canonical_dog_id']])

    def test_upstream_integrity_verification(self):
        import hashlib
        from scripts.train_uta_audio_breed import checked_bytes
        data = b'public audio fixture'
        entry = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.assertEqual(checked_bytes(data, entry), entry['sha256'])
        with self.assertRaises(ValueError): checked_bytes(data+b'x', entry)
        with self.assertRaises(ValueError): checked_bytes(data, dict(size=len(data), sha256='wrong'))

    def test_full_preparation_memmap_and_duplicate_exclusion(self):
        import csv
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        import soundfile as sf
        from scripts.train_uta_audio_breed import prepare
        rows = DogSpeakSplitTests().rows()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root/'audio'
            audio.mkdir()
            with (root/'metadata.csv').open('w') as f:
                writer=csv.DictWriter(f, fieldnames=('filename','breed','dog_id','sex'))
                writer.writeheader(); writer.writerows(rows)
            inventory = {}
            for i,row in enumerate(rows):
                # Timing/integrity-only fixtures; no animal accuracy assertion.
                amplitude = (i+1)/100 if i != 1 else .01
                path = audio/row['filename']
                if i == 2:
                    path.write_bytes(b'')
                else:
                    sf.write(path,np.full(160,amplitude,dtype=np.float32),16000,subtype='FLOAT')
                data = path.read_bytes()
                inventory[row['filename']] = dict(path='fixture/'+path.name,size=len(data),sha256=hashlib.sha256(data).hexdigest() if data else None)
            (root/'upstream_inventory.json').write_text(json.dumps(inventory))
            prepare(root, None, audio, workers=2)
            manifest = json.loads((root/'manifest.json').read_text())
            self.assertTrue(manifest['all_clips'])
            self.assertEqual(manifest['selected_clips'],len(rows))
            self.assertEqual(manifest['excluded_duplicate_clips'],2)
            self.assertEqual(manifest['excluded_unusable_clips'],1)
            self.assertEqual(len(manifest['rows']),len(rows)-3)
            waves = np.load(root/'waveforms.npy',mmap_mode='r')
            self.assertEqual(waves.shape,(len(rows)-1,32000))
            expected = {r['filename']:(i+1)/100 for i,r in enumerate(rows)}
            for row in manifest['rows']:
                self.assertAlmostEqual(float(waves[row['waveform_index'],0]),expected[row['filename']],places=6)
            with self.assertRaises(ValueError): prepare(root,None,audio,workers=2)
