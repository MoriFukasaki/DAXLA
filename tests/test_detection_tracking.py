import unittest
import numpy as np
from detection_tracking import Detection,Tracker,display_class,tile_rectangles,infer,duplicate


def detection(cls=2,score=.8,dx=0):
    return Detection(np.array([10+dx,10,50+dx,60.]),score,cls,{cls:score})


class TrackingTests(unittest.TestCase):
    def test_tiles_cover_entire_frame(self):
        mask=np.zeros((800,1700),bool)
        for x,y,x1,y1 in tile_rectangles(1700,800):mask[y:y1,x:x1]=True
        self.assertTrue(mask.all())

    def test_partial_duplicate_is_suppressed_but_neighboring_cars_are_kept(self):
        self.assertTrue(duplicate(np.array([10,10,50,100.]),np.array([12,15,48,60.])))
        self.assertFalse(duplicate(np.array([10,10,50,100.]),np.array([45,10,85,100.])))

    def test_confirm_then_short_prediction_then_expire(self):
        tracker=Tracker(30)
        self.assertFalse(tracker.update([detection()]))
        tracks=tracker.update([detection(dx=1)])
        self.assertEqual(len(tracks),1);self.assertTrue(tracks[0].observed)
        tracks=tracker.update([])
        self.assertFalse(tracks[0].observed)
        for _ in range(tracker.max_gap):tracks=tracker.update([])
        self.assertFalse(tracks)

    def test_single_weak_false_positive_not_held(self):
        tracker=Tracker(30)
        self.assertFalse(tracker.update([detection(score=.2)]))
        self.assertFalse(tracker.update([]))

    def test_vehicle_class_spike_not_immediate_switch_but_sustained_evidence_corrects(self):
        tracker=Tracker(30)
        tracker.update([detection()]);tracker.update([detection()])
        tracks=tracker.update([detection(cls=3,score=.9)])
        self.assertEqual(tracks[0].cls,2)
        for _ in range(20):tracks=tracker.update([detection(cls=3,score=.9)])
        self.assertEqual(tracks[0].cls,3)
        self.assertEqual(display_class(tracks[0]),3)
        self.assertEqual(tracks[0].id,1)

    def test_mixed_or_low_confidence_vehicle_is_not_forced_to_car(self):
        tracker=Tracker(30)
        tracker.update([detection(score=.3)]);tracks=tracker.update([detection(score=.3)])
        self.assertEqual(display_class(tracks[0]),-1)
        tracks[0].score=.6;tracks[0].votes={2:2.,3:1.9}
        self.assertEqual(display_class(tracks[0]),-1)

    def test_rendered_predictions_are_separate_from_observed_and_uncertain_vehicle(self):
        import csv,io
        from main_yolo import render_tracks
        tracker=Tracker(30)
        tracker.update([detection(score=.3)])
        tracks=tracker.update([detection(score=.3)])
        buffer=io.StringIO();writer=csv.writer(buffer)
        render_tracks(np.zeros((100,100,3),np.uint8),tracks,{2:"car"},writer,1,30)
        row=next(csv.reader(io.StringIO(buffer.getvalue())))
        self.assertEqual(row[2],"-1");self.assertEqual(row[3],"vehicle?")
        self.assertEqual(row[10],"observed")
        buffer=io.StringIO();tracks=tracker.update([])
        render_tracks(np.zeros((100,100,3),np.uint8),tracks,{2:"car"},csv.writer(buffer),2,30)
        row=next(csv.reader(io.StringIO(buffer.getvalue())))
        self.assertEqual(row[10],"predicted")

    def test_person_does_not_merge_into_motorcycle(self):
        tracker=Tracker(30)
        for _ in range(2):tracks=tracker.update([detection(0),detection(3)])
        self.assertEqual(len(tracks),2)

    def test_tiled_duplicates_use_global_coordinates_without_adding_confidence(self):
        class Array:
            def __init__(self,value):self.value=np.array(value)
            def cpu(self):return self
            def numpy(self):return self.value
        class Model:
            calls=0
            def predict(self,frame,**kwargs):
                from types import SimpleNamespace
                x=80 if self.calls==2 else 400
                self.calls+=1
                return [SimpleNamespace(boxes=SimpleNamespace(xyxy=Array([[x,100,x+40,160]]),conf=Array([.7]),cls=Array([2])))]
        detections=infer(Model(),np.zeros((480,960,3),np.uint8),960,.12,[2])
        self.assertEqual(len(detections),1)
        self.assertAlmostEqual(detections[0].score,.7)
        np.testing.assert_array_equal(detections[0].box,[400,100,440,160])



    def test_recurring_weak_neighboring_cars_are_not_lost_at_track_birth(self):
        # Actual geometry/scores from the reported region, after tile suppression.
        a=Detection(np.array([59.66,179.69,165.98,244.20]),.2357,2,{2:.2357})
        b=Detection(np.array([115.26,176.58,226.03,256.00]),.1669,2,{2:.1669})
        tracker=Tracker(30,threshold=.25,weak_threshold=.12,weak_hits=3)
        self.assertFalse(tracker.update([a,b]));self.assertFalse(tracker.update([a,b]))
        tracks=tracker.update([a,b]);self.assertEqual(len(tracks),2)
        self.assertTrue(all(t.observed for t in tracks));self.assertTrue(all(display_class(t)==-1 for t in tracks))
        self.assertTrue(any(abs(t.box[0]-115.26)<1 for t in tracks))
    def test_single_or_interrupted_weak_box_cannot_build_a_persistent_track(self):
        tracker=Tracker(30,threshold=.25,weak_threshold=.12)
        self.assertFalse(tracker.update([detection(score=.16)]));self.assertFalse(tracker.update([]))
        self.assertFalse(tracker.tracks)
        self.assertFalse(tracker.update([detection(score=.16)]));self.assertFalse(tracker.update([detection(score=.16)]))
        self.assertFalse(tracker.update([]));self.assertFalse(tracker.tracks)
    def test_below_weak_floor_and_weak_pedestrian_do_not_start_tracks(self):
        tracker=Tracker(30,threshold=.25,weak_threshold=.12)
        for _ in range(5):self.assertFalse(tracker.update([detection(score=.1),detection(cls=0,score=.16)]))
        self.assertFalse(tracker.tracks)
    def test_strong_boxes_still_confirm_after_two_frames_with_weak_support_enabled(self):
        tracker=Tracker(30,threshold=.25,weak_threshold=.12)
        self.assertFalse(tracker.update([detection()]))
        self.assertEqual(len(tracker.update([detection()])),1)


    def test_inverted_prediction_box_is_not_drawn_or_exported(self):
        import io,csv
        from types import SimpleNamespace
        from main_yolo import render_tracks,clipped_track_box
        track=SimpleNamespace(box=np.array([62.,93.,63.,92.]))
        self.assertIsNone(clipped_track_box(track,1190,410))
        buffer=io.StringIO()
        self.assertEqual(render_tracks(np.zeros((410,1190,3),np.uint8),[track],{},csv.writer(buffer),17,30),0)
        self.assertEqual(buffer.getvalue(),'')

if __name__=='__main__':unittest.main()
