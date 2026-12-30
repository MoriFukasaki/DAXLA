import unittest,tempfile,json
from pathlib import Path
import numpy as np
from detection_tracking import Detection
from source_detection import project_detection,SourceDetector


class SourceDetectionTests(unittest.TestCase):
    def test_project_uses_exact_box_transform_and_clips_to_output(self):
        detection=Detection(np.array([10,10,30,30.]),.8,3,{3:.8})
        matrix=np.array([[2.,0,-10],[0,2,-10],[0,0,1.]])
        result=project_detection(detection,matrix,np.ones((40,40)))
        np.testing.assert_array_equal(result.box,[10,10,39,39])
        self.assertEqual(result.cls,3)
        self.assertEqual(result.score,.8)

    def test_hidden_camera_does_not_draw_a_ghost_box(self):
        detection=Detection(np.array([10,10,30,30.]),.8,3,{3:.8})
        self.assertIsNone(project_detection(detection,np.eye(3),np.zeros((40,40))))
        self.assertIsNone(project_detection(detection,np.array([[1.,0,100],[0,1,0],[0,0,1]]),np.ones((40,40))))

    def test_wrong_panorama_binding_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'panorama.mp4';path.write_bytes(b'not-the-bound-video')
            path.with_suffix('.projection.json').write_text(json.dumps({'version':1,'videoSha256':'0'*64}))
            with self.assertRaisesRegex(ValueError,'does not belong'):SourceDetector(path)


if __name__=='__main__':unittest.main()
