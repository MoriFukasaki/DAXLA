import unittest
from parking_autolayout import propose


def row(frame,box,cls='car'):
    return dict(frame=str(frame),seconds=str(frame),confidence='.8',**{'class':cls},
                **dict(zip(['x1','y1','x2','y2'],map(str,box))))


class AutoLayoutTests(unittest.TestCase):
    def test_three_recurring_rows_are_not_fixed_to_example_geometry(self):
        rows=[row(i,b) for i in range(10) for b in [[10,10,50,40],[110,120,160,160],[210,250,270,310]]]
        slots=propose(rows,500,400,1,row_count=3,total_frames=10)
        self.assertEqual(len(slots),3)
        self.assertEqual({s['mapRow'] for s in slots},{0,1,2})
        self.assertTrue(all(s['confirmed'] and not s['visible'] for s in slots))
    def test_moving_vehicle_does_not_become_a_parking_position(self):
        rows=[row(i,[10+i*40,50,40+i*40,90]) for i in range(10)]
        with self.assertRaises(ValueError):propose(rows,500,200,1,total_frames=10)
    def test_motorcycles_crossing_front_road_do_not_define_car_bays(self):
        rows=[row(i,[10,50,40,90],'motorcycle') for i in range(10)]
        with self.assertRaises(ValueError):propose(rows,500,200,1,total_frames=10)
    def test_sparse_detection_support_uses_full_video_duration(self):
        rows=[row(i,[10,50,40,90]) for i in range(3)]
        with self.assertRaises(ValueError):propose(rows,500,200,1,min_support=.5,total_frames=30)
    def test_transient_boxes_and_duplicates_do_not_invent_more_slots(self):
        rows=[row(i,[10,50,40,90]) for i in range(10)]
        rows+=[row(i,[11,51,41,91]) for i in range(10)]
        rows+=[row(0,[100,50,150,90])]
        slots=propose(rows,500,200,1,total_frames=10)
        self.assertEqual(len(slots),1)

if __name__=='__main__':unittest.main()
