from fractions import Fraction
import hashlib
import unittest
from unittest.mock import patch

from backend.audio_visual.contracts import VideoFrame
from backend.audio_visual.cvat import parse_cvat_video, MAX_XML_BYTES


def timeline():
    # Unequal durations and an actual gap; nominal FPS must never replace this.
    return (VideoFrame(0,1000,'1/1000','1/100'), VideoFrame(1,1010,'1/1000','1/50'),
            VideoFrame(2,1050,'1/1000','1/40'), VideoFrame(3,1075,'1/1000','1/20'))


def box(index, attributes='', **changes):
    fields={'frame':str(index),'xtl':'10','ytl':'20','xbr':'50','ybr':'60',
            'outside':'0','occluded':'0','keyframe':'1'}
    fields.update(changes)
    return '<box '+ ' '.join(f'{key}="{value}"' for key,value in fields.items())+'>'+attributes+'</box>'


def xml(boxes, label='dog', track_id='7', source='manual', extra=''):
    return ('<annotations><version>1.1</version>'+extra+
            f'<track id="{track_id}" label="{label}" source="{source}">'+boxes+'</track></annotations>').encode()


BARK='<attribute name="Vocalization">Barking</attribute>'


class CvatIntakeTests(unittest.TestCase):
    def parse(self, raw, **kwargs):
        args=dict(recording_id='rec-source',source_sha256='a'*64,frames=timeline(),width=100,height=80)
        args.update(kwargs)
        return parse_cvat_video(raw,**args)

    def test_task_dimensions_or_flip_cannot_silently_change_coordinates(self):
        meta='<meta><task><original_size><width>100</width><height>80</height></original_size><flipped>False</flipped></task></meta>'
        result=self.parse(xml(box(0,BARK),extra=meta))
        self.assertEqual(result['geometry_binding'],'declared_size_matches_caller')
        with self.assertRaisesRegex(ValueError,'dimensions differ'):
            self.parse(xml(box(0,BARK),extra=meta.replace('<width>100','<width>50')))
        with self.assertRaisesRegex(ValueError,'Flipped'):
            self.parse(xml(box(0,BARK),extra=meta.replace('False','True')))

    def test_sparse_positive_records_preserve_original_pts_and_no_interpolation(self):
        raw=xml(box(0,BARK)+box(3,BARK))
        result=self.parse(raw)
        self.assertEqual(result['annotation_set_sha256'],hashlib.sha256(raw).hexdigest())
        self.assertEqual(result['supplied_original_frame_indices'],[0,3])
        self.assertEqual([row['original_frame_index'] for row in result['observations']],[0,3])
        self.assertEqual([row['original_pts'] for row in result['observations']],[1000,1075])
        self.assertEqual(result['observations'][0]['original_frame_end_seconds'],'101/100')
        self.assertEqual(result['observations'][1]['original_frame_duration_seconds'],'1/20')
        self.assertTrue(result['observations'][0]['explicitly_declared_barking'])
        self.assertTrue(result['observations'][0]['barking_candidate'])
        self.assertEqual(result['observations'][0]['reference_track_id'],'cvat_track_7')
        self.assertFalse(result['interpolation_performed'])
        self.assertEqual(result['frame_coverage'],'unknown')
        self.assertFalse(result['evaluation_ground_truth_approved'])
        self.assertFalse(result['automatic_enrollment_enabled'])
        self.assertIsNone(result['observations'][0]['assigned_source_track_id'])

    def test_raw_attributes_preserved_and_only_configured_exact_value_positive(self):
        for value in ('barking','BARKING',' Barking ','Whining','None','https://example.invalid/secret'):
            raw=xml(box(0,f'<attribute name="Vocalization">{value}</attribute>'))
            row=self.parse(raw)['observations'][0]
            self.assertEqual(row['vocalization_raw'],value)
            self.assertIsNone(row['explicitly_declared_barking'])
            self.assertIsNone(row['barking_candidate'])
        self.assertIsNone(self.parse(xml(box(0)))['observations'][0]['vocalization_raw'])
        row=self.parse(xml(box(0,'<attribute name="Action">Bark</attribute>')),
                       vocalization_attribute='Action',barking_value='Bark')['observations'][0]
        self.assertTrue(row['explicitly_declared_barking'])
        self.assertEqual(row['annotation_trust'],'caller_supplied_unreviewed')

    def test_nonkeyframes_and_unknown_keyframes_are_not_observations(self):
        unknown=box(2,BARK).replace(' keyframe="1"','')
        result=self.parse(xml(box(0,BARK)+box(1,BARK,keyframe='0')+unknown))
        self.assertEqual(len(result['observations']),1)
        self.assertEqual([r['original_frame_index'] for r in result['nonkeyframe_annotations']],[1,2])
        for row in result['nonkeyframe_annotations']:
            self.assertTrue(row['explicitly_declared_barking'])
            self.assertIsNone(row['barking_candidate'])
        self.assertEqual(result['nonkeyframe_annotations'][1]['geometry_provenance'],'keyframe_status_unknown')

    def test_outside_is_retained_but_not_a_visible_or_offscreen_bark(self):
        result=self.parse(xml(box(0,BARK,outside='1')+box(3,BARK,occluded='1')))
        self.assertEqual(len(result['outside_annotations']),1)
        self.assertEqual(len(result['observations']),1)
        outside=result['outside_annotations'][0]
        self.assertTrue(outside['outside'])
        self.assertTrue(outside['explicitly_declared_barking'])
        self.assertIsNone(outside['barking_candidate'])
        visible=result['observations'][0]
        self.assertTrue(visible['occluded'])
        self.assertEqual(visible['mouth_visibility'],'unknown')
        self.assertEqual(result['unlisted_frame_semantics'],'unknown_not_silent_or_offscreen')

    def test_explicit_clip_offset_is_an_index_mapping_not_a_time_shift(self):
        result=self.parse(xml(box(0,BARK)),original_frame_offset=2)
        row=result['observations'][0]
        self.assertEqual(row['cvat_frame_index'],0)
        self.assertEqual(row['original_frame_index'],2)
        self.assertEqual(row['original_pts'],1050)
        self.assertEqual(row['original_frame_start_seconds'],'21/20')
        with self.assertRaises(ValueError):self.parse(xml(box(3)),original_frame_offset=2)
        with self.assertRaises(ValueError):self.parse(xml(box(0)),original_frame_offset=-1)
        with self.assertRaises(ValueError):self.parse(xml(box(0)),original_frame_offset=True)

    def test_rejects_doctype_entities_utf16_and_deep_xml_without_opening_paths(self):
        attacks=[b'<!DOCTYPE annotations [<!ENTITY x SYSTEM "file:///etc/passwd">]><annotations>&x;</annotations>',
                 b'<!ENTITY x "boom"><annotations/>',
                 '<annotations/>'.encode('utf-16'),
                 ('<annotations><meta>'+'<a>'*40+'</a>'*40+'</meta></annotations>').encode()]
        with patch('builtins.open',side_effect=AssertionError('Must not read XML paths')):
            for raw in attacks:
                with self.assertRaises(ValueError):self.parse(raw)
            result=self.parse(xml(box(0,'<attribute name="path">/etc/passwd</attribute>'),
                                  extra='<meta><source>file:///etc/passwd</source></meta>'))
        self.assertEqual(result['observations'][0]['attributes_raw']['path'],'/etc/passwd')

    def test_rejects_image_mode_unsupported_shapes_and_duplicate_scopes(self):
        for raw in (b'<annotations><meta><task><mode>annotation</mode></task></meta></annotations>',
                    b'<annotations><image id="0" name="file:///etc/passwd"/></annotations>',
                    xml('<polygon frame="0" points="0,0;1,1;2,2"/>'),
                    xml(box(0)+box(0)),
                    b'<annotations><track id="7" label="dog"/><track id="7" label="cat"/></annotations>',
                    xml(box(0,BARK+BARK))):
            with self.assertRaises(ValueError):self.parse(raw)

    def test_unknown_labels_skip_without_becoming_negative_or_dog_observations(self):
        result=self.parse(xml(box(0,BARK),label='cat'))
        self.assertEqual(result['observations'],[])
        self.assertEqual(result['frame_coverage'],'unknown')
        self.assertEqual(result['skipped_tracks'][0]['label'],'cat')
        result=self.parse(xml(box(0,BARK),label='Dog'),allowed_labels=('Dog',))
        self.assertEqual(len(result['observations']),1)
        result=self.parse(xml(box(0,BARK),source='auto'))
        self.assertEqual(result['observations'][0]['track_annotation_source'],'auto')
        self.assertEqual(result['annotation_trust'],'caller_supplied_unreviewed')

    def test_box_and_clock_contract_rejections(self):
        for changes in ({'xtl':'nan'},{'xbr':'101'},{'xbr':'10'},{'outside':'true'},
                        {'occluded':'2'},{'rotation':'20'},{'frame':'1.5'}):
            with self.assertRaises(ValueError):self.parse(xml(box(0,**changes)))
        with self.assertRaises(ValueError):self.parse(xml(box(0)).replace(b' outside="0"',b''))
        for kwargs in ({'source_sha256':'bad'},{'width':True},{'height':0},
                       {'frames':timeline()[1:]},{'frames':()},
                       {'frames':(VideoFrame(0,0,'1/10','1'),VideoFrame(1,1,'1/10','1'))},
                       {'allowed_labels':('dog','dog')}):
            with self.assertRaises(ValueError):self.parse(xml(box(0)),**kwargs)

    def test_empty_annotation_is_unknown_not_negative_and_input_budget_enforced(self):
        result=self.parse(b'<annotations><meta><task><name>unknown</name></task></meta></annotations>')
        self.assertEqual(result['observations'],[])
        self.assertEqual(result['frame_coverage'],'unknown')
        with self.assertRaises(ValueError):self.parse(b' '*(MAX_XML_BYTES+1))
        with self.assertRaises(ValueError):self.parse('<annotations/>')


if __name__=='__main__':unittest.main()
