import csv,json,tempfile,unittest
from pathlib import Path
import cv2
import numpy as np
from minimap import Occupancy,MapView,render,digest,COLORS
from parking_overlay import SlotMatcher,draw_detection_overlay


def config():
    return {'version':1,'size':[200,120],'layoutAuthoritative':True,'slots':[
        {'id':'A','polygon':[[.1,.2],[.4,.2],[.4,.9],[.1,.9]],'confirmed':True,'visible':True,'mapRow':0,'mapColumn':0},
        {'id':'B','polygon':[[.6,.2],[.9,.2],[.9,.9],[.6,.9]],'confirmed':True,'visible':True,'mapRow':0,'mapColumn':1}]}


def det(box=None,state='observed',score=.8):
    return {'box':box or [25,40,65,90],'class':'car','state':state,'confidence':score,'id':'1'}


class BoxMapTests(unittest.TestCase):
    def test_one_shared_assignment_for_box_state_and_dot(self):
        c=config();d=SlotMatcher(c).associate(det());self.assertEqual(d['slotId'],'A')
        e=Occupancy(c)
        for i in range(31):states=e.update(i/30,[d])
        self.assertEqual(states['A'],'occupied');self.assertNotEqual(states['B'],'occupied')
        view=MapView(c,np.zeros((120,200,3),np.uint8));q,slot=view.locate(d['anchor'],preferred=d['slotId'])
        self.assertEqual(slot,'A');self.assertIsNotNone(q)
    def test_shared_boundary_is_ambiguous_not_two_occupied_bays(self):
        c=config();c['slots'][0]['polygon']=[[0,0],[.5,0],[.5,1],[0,1]];c['slots'][1]['polygon']=[[.5,0],[1,0],[1,1],[.5,1]]
        d=SlotMatcher(c).associate(det([80,30,120,90]))
        self.assertEqual(d['slotStatus'],'ambiguous');self.assertIsNone(d['slotId']);self.assertEqual(d['slotCandidates'],['A','B'])
        e=Occupancy(c)
        for i in range(120):states=e.update(i/30,[d])
        self.assertEqual(states,{'A':'unknown','B':'unknown'})
    def test_outside_vehicle_is_not_assigned_to_nearest_legal_bay(self):
        d=SlotMatcher(config()).associate(det([85,20,105,50]))
        self.assertIsNone(d['slotId']);self.assertEqual(d['slotStatus'],'outside')
    def test_overlapping_camera_regions_do_not_force_an_assignment(self):
        c=config();c['slots'][1]['polygon']=c['slots'][0]['polygon']
        self.assertEqual(SlotMatcher(c).associate(det())['slotStatus'],'ambiguous')
    def test_predicted_and_weak_boxes_remain_visible_but_cannot_confirm_occupancy(self):
        for raw in [det(state='predicted'),det(score=.2)]:
            c=config();d=SlotMatcher(c).associate(raw);e=Occupancy(c)
            for i in range(40):states=e.update(i/30,[d])
            self.assertEqual(states['A'],'unknown')
            im=np.zeros((120,200,3),np.uint8);self.assertEqual(draw_detection_overlay(im,[d],states,c),1);self.assertTrue(im.any())
    def test_free_bay_outline_does_not_invent_vehicle_box(self):
        im=np.zeros((120,200,3),np.uint8)
        self.assertEqual(draw_detection_overlay(im,[],{'A':'empty','B':'unknown'},config()),0)
        self.assertTrue(im.any())
    def test_matcher_does_not_modify_original_csv_observation(self):
        d=det();SlotMatcher(config()).associate(d);self.assertNotIn('slotId',d)
    def test_end_to_end_same_csv_drives_boxes_and_available_bays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'input.mp4';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),15,(200,120))
            self.assertTrue(writer.isOpened());image=np.full((120,200,3),235,np.uint8)
            for _ in range(60):writer.write(image)
            writer.release();cv2.imwrite(str(root/'ref.jpg'),image)
            c=config();c.update(reference='ref.jpg',videoSha256=digest(video));path=root/'config.json';path.write_text(json.dumps(c))
            csvpath=root/'boxes.csv'
            with csvpath.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['frame','seconds','class','confidence','x1','y1','x2','y2','track_id','state'])
                for n in range(60):w.writerow([n,f'{n/15:.3f}','car',.8,25,40,65,90,'1','observed'])
            csvpath.with_suffix('.detection.json').write_text(json.dumps({'inputVideoSha256':digest(video),'startSeconds':0}))
            out=root/'result';render(video,csvpath,path,out)
            report=json.loads((out/'minimap.report.json').read_text());self.assertEqual(report['boundingBoxObservations'],60)
            summary=json.loads((out/'availability-summary.json').read_text());self.assertEqual(summary['states'],{'A':'occupied','B':'empty'})
            with (out/'box-bay-links.csv').open() as f:links=list(csv.DictReader(f))
            self.assertEqual(len(links),60);self.assertTrue(all(x['slotId']=='A' for x in links))
            cap=cv2.VideoCapture(str(out/'minimap.mp4'));count=0
            while cap.read()[0]:count+=1
            cap.release();self.assertEqual(count,60)
            # Explicit previews may use a full CSV, but must export just the requested interval.
            short=root/'preview';render(video,csvpath,path,short,seconds=1)
            short_info=json.loads((short/'minimap.report.json').read_text())
            self.assertEqual(short_info['frames'],15);self.assertEqual(short_info['sourceFrames'],60)
            with (short/'box-bay-links.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),15)
            # A short modern CSV bound to the original source is valid ONLY with an explicit short interval.
            meta={'mode':'tiled_temporal','inputVideoSha256':digest(video),'startSeconds':0,'frames':15,'fps':15}
            excerpt=root/'excerpt.csv'
            with csvpath.open(newline='') as f:allrows=list(csv.reader(f))
            with excerpt.open('w',newline='') as f:csv.writer(f).writerows(allrows[:16])
            excerpt.with_suffix('.detection.json').write_text(json.dumps(meta))
            c['requireTemporalDetections']=True;path.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError,'number of frames'):
                render(video,excerpt,path,root/'bad-full')
            render(video,excerpt,path,root/'good-short',seconds=1)



    def test_two_distinct_cars_in_same_bay_are_flagged_as_conflict(self):
        c=config();c['slots'][0]['polygon']=[[0,0],[1,0],[1,1],[0,1]];c['slots']=c['slots'][:1]
        linked=SlotMatcher(c).at([det([20,20,65,90]),det([110,20,155,90])])
        self.assertTrue(all(d['slotStatus']=='conflict' and d['slotId'] is None for d in linked))
        e=Occupancy(c)
        for i in range(120):states=e.update(i/30,linked)
        self.assertEqual(states['A'],'unknown')
    def test_duplicate_boxes_are_not_mistaken_for_distinct_cars(self):
        c=config();linked=SlotMatcher(c).at([det(),det([26,41,66,91])])
        self.assertTrue(all(d['slotStatus']=='assigned' for d in linked))


    def test_current_project_cannot_silently_fall_back_to_raw_or_legacy_csv(self):
        from minimap import validate_detection_metadata
        for info in [{},{'mode':'raw'},{'mode':'tiled_temporal'}]:
            with self.assertRaises(ValueError):validate_detection_metadata({'requireTemporalDetections':True},info)
        info={'mode':'tiled_temporal','inputVideoSha256':'a'*64,'frames':60,'fps':30}
        self.assertEqual(validate_detection_metadata({'requireTemporalDetections':True},info,60,30),'tiled_temporal')
    def test_short_improved_clip_cannot_be_substituted_for_full_video(self):
        from minimap import validate_detection_metadata
        with self.assertRaisesRegex(ValueError,'number of frames'):
            validate_detection_metadata({}, {'frames':60,'fps':30},2087,30)
        with self.assertRaisesRegex(ValueError,'frame rate'):
            validate_detection_metadata({}, {'frames':60,'fps':15},60,30)


    def test_invalid_preview_duration_is_rejected_before_reading_source(self):
        for seconds in [0,-1,float('inf'),float('nan')]:
            with self.assertRaisesRegex(ValueError,'finite and positive'):
                render('missing.mp4','missing.csv','missing.json','missing-output',seconds=seconds)

if __name__=='__main__':unittest.main()
