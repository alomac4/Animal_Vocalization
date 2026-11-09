import unittest
from fractions import Fraction
from scripts.render_dog_pilot_demo import constant_timeline


class DiagnosticTimelineTests(unittest.TestCase):
    def frames(self):
        return [{'original_frame_index':83+i,'pts':83083+1001*i,'time_base':'1/30000','duration':'1001/30000'} for i in range(3)]

    def test_retains_nonzero_native_origin(self):
        self.assertEqual(constant_timeline(self.frames()),(Fraction(83083,30000),Fraction(1001,30000)))

    def test_rejects_vfr_instead_of_changing_clock(self):
        rows=self.frames();rows[2]['pts']+=1
        with self.assertRaisesRegex(ValueError,'Variable cadence'):constant_timeline(rows)

    def test_rejects_skipped_original_frames(self):
        rows=self.frames();rows[2]['original_frame_index']+=1
        with self.assertRaisesRegex(ValueError,'Nonadjacent'):constant_timeline(rows)

    def test_rejects_inconsistent_duration(self):
        rows=self.frames();rows[2]['duration']='1/30'
        with self.assertRaisesRegex(ValueError,'Variable cadence'):constant_timeline(rows)

    def test_rejects_unbounded_or_empty_frames(self):
        for rows in ([],self.frames()*40):
            with self.assertRaises(ValueError):constant_timeline(rows)
