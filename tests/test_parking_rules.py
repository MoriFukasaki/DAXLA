import unittest
import numpy as np
import cv2
from parking_rules import ParkingRules
from parking_layout import extract,bind_row
from minimap import validate,Occupancy,MapView


def config():
    return {'version':1,'size':[200,120],'slots':[],
        'forbiddenZones':[{'id':'BAN','kind':'no_parking','confirmed':True,'polygon':[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]}],
        'parkingRules':{'dwellSeconds':1,'maxGapSeconds':.4,'minConfidence':.4,'boundaryMarginPixels':2}}


def car(box=None,state='observed',cls='car'):
    return {'box':box or [60,20,100,70],'class':cls,'state':state,'confidence':.8,'id':None}


class ParkingRuleTests(unittest.TestCase):
    def test_stationary_car_requires_dwell_and_has_evidence(self):
        r=ParkingRules(config())
        for i in range(10):self.assertEqual(r.update(i/10,[car()],i),[])
        events=r.update(1,[car()],10)
        self.assertEqual(len(events),1);self.assertEqual(events[0]['type'],'no_parking_zone')
        self.assertEqual(events[0]['status'],'suspected_violation');self.assertTrue(events[0]['evidenceImage'].endswith('.jpg'))
        r.update(1.1,[car()],11);self.assertEqual(len(r.events),1)
    def test_moving_car_does_not_trigger_parking_alert(self):
        r=ParkingRules(config())
        for i in range(30):self.assertEqual(r.update(i/10,[car([20+i*4,20,60+i*4,70])],i),[])
    def test_people_and_predictions_never_start_parking_alert(self):
        for d in [car(cls='person'),car(state='predicted')]:
            r=ParkingRules(config())
            for i in range(20):self.assertEqual(r.update(i/10,[d],i),[])
    def test_unconfirmed_zone_and_edge_margin_do_not_accuse(self):
        c=config();c['forbiddenZones'][0]['confirmed']=False;r=ParkingRules(c)
        for i in range(20):self.assertEqual(r.update(i/10,[car()],i),[])
        r=ParkingRules(config())
        for i in range(20):self.assertEqual(r.update(i/10,[car([1,20,39,70])],i),[])
    def test_large_gap_resets_stationary_evidence(self):
        r=ParkingRules(config());r.update(0,[car()],0)
        self.assertEqual(r.update(5,[car()],50),[])
    def test_tree_zone_has_separate_alert_type(self):
        c=config();c['forbiddenZones'][0]['kind']='tree';r=ParkingRules(c)
        for i in range(11):events=r.update(i/10,[car()],i)
        self.assertEqual(events[0]['type'],'tree_zone')
    def test_multiple_bay_alert_needs_reviewed_geometry(self):
        c=config();c['forbiddenZones']=[]
        c['slots']=[{'id':'L','polygon':[[0,0],[.5,0],[.5,1],[0,1]],'confirmed':True,'mappingReviewed':True},
                    {'id':'R','polygon':[[.5,0],[1,0],[1,1],[.5,1]],'confirmed':True,'mappingReviewed':True}]
        d=car([60,20,140,70]);r=ParkingRules(c)
        for i in range(11):events=r.update(i/10,[d],i)
        self.assertEqual(events[0]['type'],'spans_multiple_bays')
        for s in c['slots']:s['mappingReviewed']=False
        r=ParkingRules(c)
        for i in range(11):self.assertEqual(r.update(i/10,[d],i),[])
    def test_outside_bay_requires_reviewed_coverage(self):
        c=config();c['forbiddenZones']=[];c['slots']=[{'id':'L','polygon':[[0,0],[.2,0],[.2,1],[0,1]],'confirmed':True,'mappingReviewed':True}]
        c['reviewedParkingCoverage']={'confirmed':True,'polygon':[[0,0],[1,0],[1,1],[0,1]]};r=ParkingRules(c)
        for i in range(11):events=r.update(i/10,[car()],i)
        self.assertEqual(events[0]['type'],'outside_legal_bays')
    def test_bad_settings_and_backward_time_rejected(self):
        c=config();c['parkingRules']['dwellSeconds']=float('nan')
        with self.assertRaises(ValueError):ParkingRules(c)
        r=ParkingRules(config());r.update(1,[],10)
        with self.assertRaises(ValueError):r.update(0,[],0)


class OwnerLayoutTests(unittest.TestCase):
    def test_drawn_inventory_preserves_tree_hole(self):
        im=np.full((500,400,3),255,np.uint8)
        for row,cols in [(0,[0,1,2]),(1,[0,2])]:
            for col in cols:cv2.rectangle(im,(10+col*110,10+row*220),(108+col*110,200+row*220),(235,235,235),-1)
        out=extract(im)
        self.assertEqual(len(out['slots']),5);self.assertEqual(len(out['nonParkingAreas']),1)
        self.assertTrue(out['layoutAuthoritative'])
        self.assertEqual([s['mapColumn'] for s in out['slots'] if s['mapRow']==1],[0,2])
    def test_unmapped_legal_bay_remains_unknown_without_crashing(self):
        c={'version':1,'size':[200,120],'slots':[{'id':'A','polygon':None,'mappingAvailable':False,'confirmed':False,'visible':False,'mapRect':[.1,.1,.2,.2]}]}
        validate(c);e=Occupancy(c);self.assertEqual(e.update(0,[])['A'],'unknown')
        self.assertEqual(MapView(c,np.zeros((120,200,3),np.uint8)).draw({'A':'unknown'}).shape,(380,600,3))
    def test_tree_areas_never_increase_legal_capacity(self):
        c={'version':1,'size':[200,120],'slots':[], 'nonParkingAreas':[{'id':'T','mapRect':[.1,.1,.2,.2]}]}
        validate(c);self.assertEqual(Occupancy(c).update(0,[car()]),{})
    def test_binding_offscreen_bay_is_not_invented(self):
        c={'version':1,'size':[200,120],'slots':[{'id':'A','mapRow':0,'mapColumn':0,'mapRect':[0,0,.4,1],'polygon':None,'mappingAvailable':False,'confirmed':False,'visible':False},
            {'id':'B','mapRow':0,'mapColumn':1,'mapRect':[.5,0,1,1],'polygon':None,'mappingAvailable':False,'confirmed':False,'visible':False}]}
        bind_row(c,0,[[-200,10],[200,10],[200,100],[-200,100]])
        self.assertFalse(c['slots'][0]['mappingAvailable']);self.assertTrue(c['slots'][1]['mappingAvailable']);validate(c)

if __name__=='__main__':unittest.main()
