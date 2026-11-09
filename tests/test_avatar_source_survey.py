import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

from scripts.survey_avatar_dog_sources import BoundedRanges, extract_member


class AvatarSourceSurveyTests(unittest.TestCase):
    def member(self):
        name = 'abcdefghijk_00000/00001.json'
        data = json.dumps({'video_id': 'abcdefghijk_0', 'frame_number': 1,
                           'annotations': []}, separators=(',', ':')).encode()
        encoder = zlib.compressobj(wbits=-15)
        payload = encoder.compress(data) + encoder.flush()
        entry = {'name': name, 'method': 8, 'size': len(data),
                 'compressed': len(payload), 'offset': 17, 'crc': zlib.crc32(data)}
        header = struct.pack('<4s5H3I2H', b'PK\x03\x04', 20, 0, 8, 0, 0,
                             entry['crc'], len(payload), len(data), len(name), 0)
        class Reader:
            def read(self, offset, length):
                if offset != 17:
                    raise AssertionError('Wrong archive offset')
                return (header + name.encode() + payload).ljust(length, b'\x00')
        return entry, data, Reader()

    def test_exact_members_do_not_reuse_pretty_printed_example_cache(self):
        entry, data, reader = self.member()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            legacy = root / 'annotations' / entry['name']
            legacy.parent.mkdir(parents=True)
            legacy.write_text(json.dumps(json.loads(data), indent=2))
            before = legacy.read_bytes()
            result = extract_member(entry, root, reader)
            self.assertFalse(result['cached'])
            self.assertEqual((root / 'survey-annotations' / entry['name']).read_bytes(), data)
            self.assertEqual(legacy.read_bytes(), before)

    def test_verified_cache_never_reaches_network(self):
        entry, data, reader = self.member()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            extract_member(entry, root, reader)
            with patch.object(reader, 'read', side_effect=AssertionError('Unexpected network')):
                self.assertTrue(extract_member(entry, root, reader)['cached'])

    def test_corrupted_member_is_not_published(self):
        entry, _, reader = self.member()
        entry['crc'] ^= 1
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'CRC'):
                extract_member(entry, Path(folder), reader)
            self.assertFalse((Path(folder) / 'survey-annotations').exists())

    def test_archive_paths_and_expansion_caps_fail_before_network(self):
        entry, _, reader = self.member()
        with tempfile.TemporaryDirectory() as folder, patch.object(reader, 'read') as read:
            for changes in ({'name': '../escape.json'}, {'size': 131073}, {'compressed': 65537}):
                with self.assertRaises(ValueError):
                    extract_member({**entry, **changes}, Path(folder), reader)
            read.assert_not_called()

    def test_ignored_range_rejected_without_consuming_full_archive(self):
        class Response(io.BytesIO):
            status = 200
            headers = {}
            def read(self, *args):
                raise AssertionError('Full archive must not be read')
        with patch('urllib.request.urlopen', return_value=Response(b'')):
            with self.assertRaisesRegex(ValueError, 'exact bounded range'):
                BoundedRanges().read(0, 32)

    def test_global_network_cap_reserved_before_request(self):
        reader = BoundedRanges()
        with patch('urllib.request.urlopen') as request:
            with self.assertRaisesRegex(ValueError, 'budget'):
                reader.read(0, 2_000_000)
            request.assert_not_called()


if __name__ == '__main__':
    unittest.main()
