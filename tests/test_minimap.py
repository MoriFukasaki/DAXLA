import csv,json,tempfile,unittest
from pathlib import Path
import numpy as np
from minimap import Occupancy,MapView,validate,read_detections


def configuration(confirmed=True,visible=True):
    return {'version':1,'size':[100,100],'ground':None,'slots':[{'id':'P01','polygon':[[.1,.1],[.9,.1],[.9,.9],[.1,.9]],'confirmed':confirmed,'visible':visible}]}


def detection(kind='car',state='observed',score=.8):
    return {'box':[20,20,80,80],'class':kind,'confidence':score,'state':state,'id':'1'}


class MinimapTests(unittest.TestCase):
    def test_draft_never_becomes_empty(self):
        e=Occupancy(configuration(False))
        for i in range(150):self.assertEqual(e.update(i/30,[])['P01'],'unknown')
    def test_occluded_never_becomes_empty(self):
        e=Occupancy(configuration(visible=False))
        for i in range(150):self.assertEqual(e.update(i/30,[])['P01'],'unknown')
    def test_empty_requires_three_seconds(self):
        e=Occupancy(configuration())
        for i in range(90):self.assertEqual(e.update(i/30,[])['P01'],'unknown')
        self.assertEqual(e.update(3,[])['P01'],'empty')
    def test_occupied_requires_stable_evidence(self):
        e=Occupancy(configuration())
        for i in range(30):self.assertEqual(e.update(i/30,[detection()])['P01'],'unknown')
        self.assertEqual(e.update(1,[detection()])['P01'],'occupied')
    def test_new_vehicle_immediately_revokes_empty(self):
        e=Occupancy(configuration(),empty_seconds=0)
        self.assertEqual(e.update(0,[])['P01'],'empty')
        self.assertEqual(e.update(.1,[detection()])['P01'],'unknown')
    def test_predicted_uncertain_and_person_cannot_occupy(self):
        for d in [detection(state='predicted'),detection(kind='person'),detection(score=.2),detection(kind='vehicle?')]:
            e=Occupancy(configuration())
            for i in range(150):self.assertEqual(e.update(i/30,[d])['P01'],'unknown')
    def test_gap_and_backward_time(self):
        e=Occupancy(configuration(),empty_seconds=0)
        self.assertEqual(e.update(0,[])['P01'],'empty')
        self.assertEqual(e.update(1,[])['P01'],'unknown')
        with self.assertRaises(ValueError):e.update(.1,[])
    def test_moving_track_not_occupied(self):
        e=Occupancy(configuration(),occupied_seconds=.1)
        e.update(0,[detection()]);d=detection();d['box']=[25,20,85,80]
        self.assertEqual(e.update(.1,[d])['P01'],'unknown')
    def test_invalid_polygons_and_duplicate_ids(self):
        c=configuration();c['slots'][0]['polygon']=[[0,0],[1,1],[0,1],[1,0]]
        with self.assertRaises(ValueError):validate(c)
        c=configuration();c['slots']*=2
        with self.assertRaises(ValueError):validate(c)
    def test_ground_projection(self):
        c=configuration();c['ground']=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]
        view=MapView(c,np.zeros((100,100,3),np.uint8))
        np.testing.assert_allclose(view.points([[10,10],[90,90]]),[[0,0],[599,259]],atol=.01)
        self.assertEqual(view.draw({'P01':'unknown'}).shape,(380,600,3))
    def test_wrong_csv_and_nan_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'boxes.csv'
            for x in ['nan','150']:
                path.write_text('frame,seconds,class,confidence,x1,y1,x2,y2\n0,0,car,.8,10,10,'+x+',50\n')
                with self.assertRaises(ValueError):read_detections(path,100,100,30)


    def test_wrong_video_and_unbound_csv_fail_before_writing_output(self):
        from minimap import render, digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'video.mp4';video.write_bytes(b'fixture')
            config=configuration();config['reference']='image.jpg';config['videoSha256']='0'*64
            path=root/'config.json';path.write_text(json.dumps(config));out=root/'result'
            with self.assertRaisesRegex(ValueError,'Different scene'):
                render(video,root/'boxes.csv',path,out)
            self.assertFalse(out.exists())
            config['videoSha256']=digest(video);path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'no matching video binding'):
                render(video,root/'boxes.csv',path,out)
            self.assertFalse(out.exists())
    def test_input_metadata_shape_and_slot_types(self):
        for invalid in [[],{},None]:
            with self.assertRaises(ValueError):validate(invalid)
        c=configuration();c['slots']=[None]
        with self.assertRaises(ValueError):validate(c)


    def test_flat_layout_has_solid_state_colors_not_camera_texture(self):
        from minimap import COLORS
        c=configuration();c['slots'][0].update(mapRow=0,mapColumn=0)
        view=MapView(c,np.random.default_rng(1).integers(0,255,(100,100,3),dtype=np.uint8))
        for state in ['empty','occupied','unknown']:
            image=view.draw({'P01':state})
            np.testing.assert_array_equal(image[80,20],COLORS[state])
        np.testing.assert_array_equal(view.draw({'P01':'unknown'})[65,1],[255,255,255])
    def test_slot_positions_follow_assigned_row_column(self):
        c=configuration();c['slots']=[dict(c['slots'][0],id='LEFT',mapRow=1,mapColumn=0),
                                     dict(c['slots'][0],id='RIGHT',mapRow=0,mapColumn=1)]
        view=MapView(c,np.zeros((100,100,3),np.uint8))
        self.assertGreater(view.rectangles['LEFT'][1],view.rectangles['RIGHT'][1])
        self.assertLess(view.rectangles['LEFT'][0],view.rectangles['RIGHT'][0])
    def test_unmapped_position_is_not_guessed(self):
        view=MapView(configuration(),np.zeros((100,100,3),np.uint8))
        self.assertEqual(view.locate((0,0)),(None,None))
        q,key=view.locate((50,50));self.assertEqual(key,'P01');self.assertTrue(np.isfinite(q).all())
    def test_aisle_zone_maps_person_positions_separately_from_slots(self):
        c=configuration();c['slots']=[];c['mapZones']=[{'polygon':[[0,0],[1,0],[1,1],[0,1]],'mapRect':[.1,.4,.9,.6]}]
        view=MapView(c,np.zeros((100,100,3),np.uint8));q,key=view.locate((50,50))
        np.testing.assert_allclose(q,[300,130],atol=.01);self.assertIsNone(key)
    def test_invalid_layout_coordinates_and_duplicate_cells(self):
        c=configuration();c['slots'][0]['mapRow']=-1
        with self.assertRaises(ValueError):validate(c)
        c=configuration();c['slots']=[dict(c['slots'][0],id='A',mapRow=0,mapColumn=0),dict(c['slots'][0],id='B',mapRow=0,mapColumn=0)]
        with self.assertRaises(ValueError):validate(c)


    def test_positive_vehicle_can_occupy_partially_visible_confirmed_region(self):
        e=Occupancy(configuration(visible=False))
        for i in range(31):state=e.update(i/30,[detection()])['P01']
        self.assertEqual(state,'occupied')
        self.assertEqual(e.update(31/30,[])['P01'],'unknown')
    def test_horizontal_span_preserves_actual_row_gaps(self):
        c=configuration();c['slots'][0]['mapSpan']=[.2,.3]
        view=MapView(c,np.zeros((100,100,3),np.uint8))
        self.assertAlmostEqual(view.rectangles['P01'][0],12+576*.2)
        self.assertAlmostEqual(view.rectangles['P01'][2],12+576*.3)

if __name__=='__main__':unittest.main()
