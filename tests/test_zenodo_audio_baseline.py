"""Failure-boundary tests for the partial archive acquisition experiment."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib
import zipfile
from scripts.evaluate_zenodo_dog_audio import RangeReader, directory, extract, annotations, clock_seconds, support_diagnostic

class Response(io.BytesIO):
    def __init__(self,data,status=206,content_range='bytes 0-2/10'):
        super().__init__(data);self.status=status;self.headers={'Content-Range':content_range}

class ZenodoRangeTests(unittest.TestCase):
    def test_overlapping_candidate_support_counted_once(self):
        scores=[{"start":0,"end":1,"bark_candidate":True},{"start":.5,"end":1.5,"bark_candidate":True}]
        value=support_diagnostic(scores,[{"start":.25,"end":.75}])
        self.assertEqual(value["candidate_support_seconds"],1.5)
        self.assertEqual(value["candidate_support_outside_reference_seconds"],1.)

    def test_native_rational_clock(self):
        self.assertEqual(clock_seconds("1/2"),.5)
        self.assertEqual(clock_seconds("3/2"),1.5)

    def test_ignored_range_rejected_before_body_read(self):
        with patch('urllib.request.urlopen',return_value=Response(b'full body',200)):
            with self.assertRaisesRegex(ValueError,'honor'):RangeReader('https://example.org',10).read(0,3)
    def test_wrong_range_rejected(self):
        with patch('urllib.request.urlopen',return_value=Response(b'abc',content_range='bytes 1-3/10')):
            with self.assertRaisesRegex(ValueError,'honor'):RangeReader('https://example.org',10).read(0,3)
    def test_budget_rejected_before_request(self):
        reader=RangeReader('https://example.org',10,cap=2)
        with patch('urllib.request.urlopen') as call:
            with self.assertRaisesRegex(ValueError,'budget'):reader.read(0,3)
            call.assert_not_called()
    def test_exact_response_and_budget_accounting(self):
        reader=RangeReader('https://example.org',10,cap=3)
        with patch('urllib.request.urlopen',return_value=Response(b'abc')):self.assertEqual(reader.read(0,3),b'abc')
        self.assertEqual(reader.used,3)
        with self.assertRaises(ValueError):reader.read(3,1)
    def test_oversized_member_never_requested(self):
        entry={'flags':0,'size':2,'compressed':30_000_001}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'oversized'):extract(None,'safe.wav',entry,Path(d)/'safe.wav')
    def test_cached_crc_mismatch_rejected(self):
        entry={'flags':0,'size':3,'compressed':3,'crc':zlib.crc32(b'abc')}
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'safe.wav';target.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'Cached'):extract(None,'safe.wav',entry,target)
    def test_zip_name_cannot_change_destination(self):
        # Targets are explicit caller-selected paths; archive paths are never extracted.
        entry={'flags':0,'size':3,'compressed':3,'crc':zlib.crc32(b'abc')}
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'safe.wav';target.write_bytes(b'abc')
            extract(None,'../../elsewhere.wav',entry,target)
            self.assertEqual(list(Path(d).iterdir()),[target])
    def test_infinite_annotation_endpoint_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'annotations.zip'
            with zipfile.ZipFile(target,'w') as archive:
                archive.writestr('04 Annotations/SecondLayer/P-01.Table','tmin\ttier\ttext\ttmax\n0\tcalls\tPant\tinf\n')
            with self.assertRaisesRegex(ValueError,'interval'):annotations(target)
    def test_oversized_annotation_table_rejected_before_read(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'annotations.zip'
            with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr('04 Annotations/SecondLayer/P-01.Table','x'*1_000_001)
            with self.assertRaisesRegex(ValueError,'table exceeds'):annotations(target)
    def test_truncated_zip_rejected(self):
        class Reader:
            size=10
            def read(self,a,b):return b'invalidZIP'
        with self.assertRaisesRegex(ValueError,'end record'):directory(Reader())

if __name__=='__main__':unittest.main()
