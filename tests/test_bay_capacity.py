import unittest
import numpy as np
from minimap import MapView
from parking_overlay import SlotMatcher,maximum_assignment,same_vehicle_box
from test_box_presence import cfg,box


class BayCapacityTests(unittest.TestCase):
    def test_adjacent_label_requires_free_unobscured_neighbor(self):
        c=cfg()
        c['adjacentVehicleLabels']=True
        c['slots'][1]['polygon']=[[.4,.2],[.8,.2],[.8,.9],[.4,.9]]
        edge=dict(box(),id='2',box=[55,40,84,90])
        locked=dict(box(),id='3',box=[100,40,140,90])
        def match(*others):
            return SlotMatcher(c).at([box(),edge,*others])[1]
        self.assertEqual(match()['slotStatus'],'adjacent')
        self.assertEqual(match()['slotId'],'B')
        self.assertIsNone(match(locked)['slotId'])
        c['slots'][1]['treeOccluded']=True
        self.assertIsNone(match()['slotId'])

    def test_banyan_zone_precedes_bay_assignment(self):
        c=cfg()
        c['forbiddenZones']=[dict(id='LEFT-OF-BANYAN',confirmed=True,overlayLabel='VP',
            projectOnMap=True,polygon=c['slots'][0]['polygon'])]
        car,person=SlotMatcher(c).at([box('vehicle?'),box('person')])
        self.assertIsNone(car['slotId'])
        self.assertEqual(car['slotStatus'],'prohibited')
        self.assertTrue(car['projectOnMap'])
        self.assertNotIn('zoneLabel',person)

    def test_global_assignment_avoids_greedy_double_booking(self):
        self.assertEqual(maximum_assignment([[.9,.8],[.85,0]]),[1,0])
    def test_more_vehicles_than_bays_leaves_excess_unassigned(self):
        assignment=maximum_assignment([[1],[2],[3]])
        self.assertEqual(sum(v is not None for v in assignment),1)
        self.assertEqual(assignment[2],0)
    def test_no_spatial_match_does_not_force_a_free_bay(self):
        self.assertEqual(maximum_assignment([[0,0],[0,0]]),[None,None])
        d=box();d['box']=[190,0,199,10]
        self.assertIsNone(SlotMatcher(cfg()).at([d])[0]['slotId'])
    def test_same_car_duplicate_boxes_do_not_take_two_bays(self):
        c=cfg();c['slots'][1]['polygon']=c['slots'][0]['polygon']
        a=box();b=box();b['box']=[26,41,66,91];b['id']='2'
        result=SlotMatcher(c).at([a,b])
        self.assertEqual(sum(d['slotId'] is not None for d in result),1)
        self.assertEqual(sum(d['slotStatus']=='duplicate' for d in result),1)
    def test_neighboring_grey_cars_are_not_merged_as_duplicates(self):
        self.assertFalse(same_vehicle_box([59.66,179.69,165.98,244.2],[115.26,176.58,226.03,256]))
    def test_person_does_not_consume_vehicle_capacity(self):
        a=box();person=box('person');result=SlotMatcher(cfg()).at([person,a])
        self.assertEqual(result[1]['slotId'],'A')
    def test_map_draws_only_one_vehicle_marker_for_one_bay(self):
        c=cfg();view=MapView(c,np.zeros((120,200,3),np.uint8));d=SlotMatcher(c).at([box()])[0]
        states={'A':'occupied','B':'unknown'}
        one=view.draw(states,[d]);two=view.draw(states,[d,dict(d)])
        np.testing.assert_array_equal(one,two)

if __name__=='__main__':unittest.main()
