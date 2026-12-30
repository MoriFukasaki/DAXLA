import unittest
import numpy as np
from minimap import Occupancy,MapView
from parking_overlay import SlotMatcher,draw_detection_overlay


def cfg():
    return {'version':1,'size':[200,120],'occupancyMode':'box_presence','layoutAuthoritative':True,'slots':[
        {'id':'A','polygon':[[.1,.2],[.4,.2],[.4,.9],[.1,.9]],'confirmed':True,'visible':False,'mapRow':0,'mapColumn':0},
        {'id':'B','polygon':[[.6,.2],[.9,.2],[.9,.9],[.6,.9]],'confirmed':True,'visible':True,'mapRow':0,'mapColumn':1}]}


def box(cls='car',state='observed'):
    return {'box':[25,40,65,90],'class':cls,'state':state,'confidence':.13,'id':'1'}


class SimpleBoxPresenceTests(unittest.TestCase):
    def test_canopy_excludes_assignments_even_with_stale_link(self):
        c=cfg()
        c['slots'][0].update(visible=True,treeOccluded=True)
        engine=Occupancy(c)
        self.assertEqual(engine.update(0,[])['A'],'unknown')
        self.assertIsNone(SlotMatcher(c).at([box()])[0]['slotId'])
        self.assertEqual(engine.update(.1,[dict(box(),slotId='A')])['A'],'unknown')
        self.assertEqual(engine.update(.2,[])['A'],'unknown')

    def test_weak_box_marks_occupied_on_first_frame_without_waiting(self):
        self.assertEqual(Occupancy(cfg()).update(0,[box()]),{'A':'occupied','B':'empty'})
    def test_vehicle_question_and_predicted_boxes_count_if_displayed(self):
        for d in [box('vehicle?'),box(state='predicted')]:
            self.assertEqual(Occupancy(cfg()).update(0,[d])['A'],'occupied')
    def test_people_do_not_occupy_car_bays(self):
        self.assertEqual(Occupancy(cfg()).update(0,[box('person')])['A'],'unknown')
    def test_no_box_does_not_make_hidden_area_available(self):
        self.assertEqual(Occupancy(cfg()).update(0,[]),{'A':'unknown','B':'empty'})
    def test_two_boxes_do_not_turn_one_occupied_bay_unknown(self):
        c=cfg();c['slots'][0]['polygon']=[[0,0],[1,0],[1,1],[0,1]];c['slots']=c['slots'][:1]
        a=box();b=box();b['box']=[110,40,155,90]
        linked=SlotMatcher(c).at([a,b]);self.assertEqual(sum(d['slotId']=='A' for d in linked),1);self.assertEqual(sum(d['slotStatus']=='conflict' for d in linked),1)
        self.assertEqual(Occupancy(c).update(0,linked),{'A':'occupied'})
    def test_boundary_box_chooses_best_overlap_instead_of_becoming_unknown(self):
        c=cfg();c['slots'][0]['polygon']=[[0,0],[.5,0],[.5,1],[0,1]];c['slots'][1]['polygon']=[[.5,0],[1,0],[1,1],[.5,1]]
        d=box();d['box']=[80,20,120,80];linked=SlotMatcher(c).at([d])
        self.assertEqual(linked[0]['slotStatus'],'assigned');states=Occupancy(c).update(0,linked)
        self.assertEqual(sum(s=='occupied' for s in states.values()),1)
    def test_outside_box_cannot_invent_a_parking_bay(self):
        d=box();d['box']=[190,0,199,10]
        self.assertEqual(Occupancy(cfg()).update(0,[d]),{'A':'unknown','B':'empty'})
    def test_simple_mode_coloring_matches_occupied_map_even_for_low_score(self):
        c=cfg();d=SlotMatcher(c).at([box('vehicle?')]);states=Occupancy(c).update(0,d)
        image=np.zeros((120,200,3),np.uint8)
        self.assertEqual(draw_detection_overlay(image,d,states,c),1)
        self.assertTrue(image.any());self.assertEqual(states['A'],'occupied')

if __name__=='__main__':unittest.main()
