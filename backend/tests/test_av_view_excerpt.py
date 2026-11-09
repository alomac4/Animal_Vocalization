import unittest
from fractions import Fraction
from scripts.prepare_dog_view_excerpt import excerpt_mapping


class ViewExcerptMappingTests(unittest.TestCase):
    def frames(self):return [{'original_frame_index':i,'pts':1001*i,'time_base':'1/30000','duration':'1001/30000'} for i in range(100)]
    def mapping(self,**kwargs):
        args=dict(frames=self.frames(),first=10,end=50,rectangle=[0,0,640,360],width=1280,height=720,sample_rate=48000,audio_origin='0');args.update(kwargs);return excerpt_mapping(**args)
    def test_derived_and_parent_identity_remain_distinct(self):
        m=self.mapping();self.assertEqual(m['derived_frame_map'][0]['derived_frame_index'],0);self.assertEqual(m['derived_frame_map'][0]['parent_original_frame_index'],10)
        self.assertEqual(m['audio_start_sample'],16016);self.assertEqual(m['parent_interval_seconds'][0],'1001/3000')
    def test_nonzero_audio_origin(self):self.assertEqual(self.mapping(audio_origin='1/10')['audio_start_sample'],11216)
    def test_rounding_bounded_to_half_sample(self):
        m=self.mapping(sample_rate=44100)
        for k in ['audio_start_rounding_error_seconds','audio_end_rounding_error_seconds']:self.assertLessEqual(abs(Fraction(m[k])),Fraction(1,88200))
    def test_rejects_vfr(self):
        rows=self.frames();rows[20]['pts']+=1
        with self.assertRaises(ValueError):self.mapping(frames=rows)
    def test_rejects_invalid_view(self):
        for box in ([0,0,641,360],[-2,0,640,360],[0,0,1300,360]):
            with self.assertRaises(ValueError):self.mapping(rectangle=box)
    def test_rejects_bad_range_or_negative_audio(self):
        for kw in [dict(first=-1),dict(end=101),dict(first=50,end=50),dict(audio_origin='10')]:
            with self.assertRaises(ValueError):self.mapping(**kw)
