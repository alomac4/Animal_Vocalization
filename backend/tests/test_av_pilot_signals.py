import copy
import unittest

from backend.audio_visual.pilot_signals import pilot_synchrony


def fixture():
    frames=[{'original_frame_index':i,'pts':20*i,'time_base':'1/1000','duration':'1/50'} for i in range(13)]
    prep={'recording_id':'r','run_id':'run','source_sha256':'a'*64,'frames':frames,
          'observations':[{'tracklet_id':'t','original_frame_index':i} for i in range(13)],
          'audio':{'sample_rate':1000,'decoded_excerpt_sample_frames':300,
              'excerpt_start_original_sample':0,'stream_start_seconds':'0',
              'envelope_kind':'20ms_original_rate_multichannel_RMS',
              'envelope':[{'start_sample':20*i,'end_sample':20*(i+1),'rms':(i%4)*.1} for i in range(15)]}}
    pairs=[{'recording_id':'r','visual_run_id':'run','tracklet_id':'t',
            'previous_original_frame_index':i-1,'original_frame_index':i,'available':True,
            'local_motion':(i%4)*.1,'global_motion':.01,
            'compensated_motion':(i%4)*.08,'compensated_global_motion':.005,
            'whole_dog_motion_available':True,'whole_dog_motion':(i%4)*.15} for i in range(1,13)]
    return prep,pairs


def condition(report,name):
    return next(row for row in report[0]['conditions'] if row['condition']==name)


class PilotSignalsTests(unittest.TestCase):
    def test_primary_unknown_separate_zero_correction_and_deterministic_controls(self):
        prep,pairs=fixture(); before=copy.deepcopy((prep,pairs))
        result=pilot_synchrony(prep,pairs)
        self.assertEqual((prep,pairs),before)
        self.assertEqual(result,pilot_synchrony(prep,pairs))
        self.assertEqual(result[0]['measured_pairs'],12)
        self.assertEqual(result[0]['possible_pairs'],12)
        self.assertEqual(len(result[0]['conditions']),3)
        for row in result[0]['conditions']:
            primary=row['primary_unverified_alignment']
            diagnostic=row['container_zero_correction_diagnostic_only']
            self.assertEqual(primary['alignment_status'],'unverified')
            self.assertIsNone(primary['timing']['audio_offset_seconds'])
            self.assertIsNone(primary['primary']['local']['correlation'])
            self.assertEqual(diagnostic['alignment_status'],'supplied_offset')
            self.assertEqual(diagnostic['timing']['audio_offset_seconds'],'0')
            self.assertEqual(diagnostic['policy']['fixed_lag_seconds'],'0')
            self.assertEqual(diagnostic['ablations']['shuffle_seed'],0)
            self.assertGreater(diagnostic['signal_quality']['local_observed_usable_frames'],0)
            self.assertFalse(row['physical_alignment_verified'])
            self.assertEqual(diagnostic['ablations']['attribution_ablation_status'],'not_evaluated_no_attribution_model')

    def test_missing_motion_fields_are_unavailable_not_fabricated_zero(self):
        prep,pairs=fixture()
        for row in pairs:
            for key in ('local_motion','global_motion','whole_dog_motion','whole_dog_motion_available'):
                row.pop(key)
        result=pilot_synchrony(prep,pairs)
        raw=condition(result,'raw_mouth_vs_head')['container_zero_correction_diagnostic_only']
        stabilized=condition(result,'stabilized_mouth_vs_head')['container_zero_correction_diagnostic_only']
        whole=condition(result,'whole_dog_motion')['container_zero_correction_diagnostic_only']
        self.assertEqual(raw['signal_quality']['local_observed_usable_frames'],0)
        self.assertEqual(raw['primary']['local']['status'],'insufficient_paired_evidence')
        self.assertGreater(stabilized['signal_quality']['local_observed_usable_frames'],0)
        self.assertEqual(whole['signal_quality']['local_observed_usable_frames'],0)
        self.assertEqual(whole['primary']['local']['status'],'insufficient_paired_evidence')
        self.assertEqual(whole['policy']['region_kind'],'whole_dog_original_pixel_overlap')
        self.assertEqual(len(pilot_synchrony(prep,pairs,include_whole_dog=False)[0]['conditions']),2)

    def test_unknown_audio_values_and_known_nonzero_origin_remain_distinct(self):
        prep,pairs=fixture()
        for feature in prep['audio']['envelope']:feature.pop('rms')
        row=condition(pilot_synchrony(prep,pairs),'raw_mouth_vs_head')['container_zero_correction_diagnostic_only']
        self.assertEqual(row['signal_quality']['available_audio_grid_points'],0)
        self.assertEqual(row['primary']['local']['status'],'insufficient_paired_evidence')
        prep,pairs=fixture();prep['audio']['stream_start_seconds']='5'
        row=condition(pilot_synchrony(prep,pairs),'raw_mouth_vs_head')['container_zero_correction_diagnostic_only']
        self.assertEqual(row['timing']['audio_stream_start_seconds'],'5')
        self.assertEqual(row['signal_quality']['available_audio_grid_points'],0)
        for value in (None,0.0,True):
            prep['audio']['stream_start_seconds']=value
            with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)
        prep['audio'].pop('stream_start_seconds')
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)

    def test_empty_measurements_or_no_tracks_returns_empty_features(self):
        prep,_=fixture()
        self.assertEqual(pilot_synchrony(prep,[]),[])
        prep['observations']=[]
        self.assertEqual(pilot_synchrony(prep,[],include_whole_dog=False),[])

    def test_scope_frame_pair_order_and_original_pts_rejected(self):
        for changes in ({'recording_id':'other'},{'visual_run_id':'other'},
                        {'source_sha256':'b'*64},{'tracklet_id':'other'},
                        {'original_frame_index':999},{'previous_original_frame_index':999},
                        {'pts':21},{'time_base':'1/30'},{'presentation_seconds':'.1'},
                        {'available':1},{'local_motion':float('nan')},{'motion_units':'pixels_per_second'}):
            prep,pairs=fixture();pairs[0].update(changes)
            with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)
        prep,pairs=fixture()
        with self.assertRaises(ValueError):pilot_synchrony(prep,list(reversed(pairs)))
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs+[pairs[-1]])
        prep['frames'][1]['recording_id']='other'
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)

    def test_sparse_original_frames_do_not_gain_motion_cadence(self):
        prep,pairs=fixture()
        prep['frames']=prep['frames'][::2];prep['observations']=prep['observations'][::2]
        sparse=[]
        for i in range(2,13,2):
            sparse.append({'tracklet_id':'t','previous_original_frame_index':i-2,
                           'original_frame_index':i,'available':False})
        result=pilot_synchrony(prep,sparse)
        row=condition(result,'raw_mouth_vs_head')['container_zero_correction_diagnostic_only']
        self.assertEqual(row['signal_quality']['local_observed_usable_frames'],0)
        self.assertTrue(row['signal_quality']['insufficient_visual_cadence'])
        self.assertEqual(row['primary']['local']['status'],'insufficient_paired_evidence')
        sparse[0].update(available=True,local_motion=.1)
        with self.assertRaises(ValueError):pilot_synchrony(prep,sparse)

    def test_invalid_original_clock_audio_support_and_budgets(self):
        prep,pairs=fixture();prep['frames'][1]['pts']=0
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)
        prep,pairs=fixture();prep['frames'][1]['time_base']='1/2000'
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)
        prep,pairs=fixture();prep['audio']['excerpt_start_original_sample']=50
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)
        prep,pairs=fixture();prep['audio']['envelope'][0]['end_sample']=30
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)
        prep,pairs=fixture()
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs*300)
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs,include_whole_dog=1)
        prep['frames']*=8
        with self.assertRaises(ValueError):pilot_synchrony(prep,pairs)


if __name__=='__main__':unittest.main()
