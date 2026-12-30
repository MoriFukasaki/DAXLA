"""Detect in original camera views, project only into their visible panorama regions."""
import hashlib,json
from pathlib import Path
import cv2
import numpy as np
from camera_geometry import ClockReader, stabilization
from detection_tracking import Detection,infer,duplicate,VEHICLES


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def project_detection(detection,matrix,weight):
    x,y,x1,y1=detection.box
    corners=np.float32([[[x,y],[x1,y],[x1,y1],[x,y1]]])
    homogeneous=np.c_[corners[0],np.ones(4)]@matrix.T
    if np.min(homogeneous[:,2])<=1e-6:return None
    points=cv2.perspectiveTransform(corners,matrix)[0]
    height,width=weight.shape
    lo=points.min(0);hi=points.max(0)
    lo=np.maximum(lo,[0,0]);hi=np.minimum(hi,[width-1,height-1])
    if np.min(hi-lo)<3:return None
    # Use a small grid within the projected object to reject views hidden by the chosen seam.
    xs=np.linspace(lo[0],hi[0],5).round().astype(int)
    ys=np.linspace(lo[1],hi[1],5).round().astype(int)
    visible=weight[np.ix_(ys,xs)]
    if np.mean(visible>=.5)<.4:return None
    return Detection(np.r_[lo,hi].astype(float),detection.score,detection.cls,dict(detection.votes))


class SourceDetector:
    def __init__(self,video):
        self.captures=[]
        try:
            video=Path(video)
            metadata=json.loads(video.with_suffix('.projection.json').read_text(encoding='utf-8'))
            if metadata.get('version')!=1 or digest(video)!=metadata['videoSha256']:
                raise ValueError('Projection metadata does not belong to this panorama')
            self.cameras=[]
            with np.load(video.with_suffix('.projection.npz'),allow_pickle=False) as masks:
                for camera in metadata['cameras']:
                    path=Path(camera['path'])
                    if digest(path)!=camera['sha256']:raise ValueError('Source camera file changed after stitching')
                    cap=cv2.VideoCapture(str(path));self.captures.append(cap)
                    size=(int(cap.get(3)),int(cap.get(4)))
                    if tuple(camera['sourceSize'])!=size:raise ValueError('Source dimensions changed')
                    weight=masks['weight_'+str(camera['slot'])].astype(np.float32)
                    if weight.shape!=(metadata['height'],metadata['width']):raise ValueError('Projection mask shape mismatch')
                    camera={**camera,'times':np.array(camera['times']),'motion':np.array(camera['motion'])}
                    camera['reader']=ClockReader(cap);camera['weight']=weight
                    camera['base']=np.array(camera['matrix'],dtype=float)
                    camera['scale']=np.diag([camera['workingSize'][0]/size[0],camera['workingSize'][1]/size[1],1.])
                    self.cameras.append(camera)
        except BaseException:
            self.close();raise

    def close(self):
        for capture in self.captures:capture.release()

    def at(self,time,model,image_size,confidence,classes):
        candidates=[]
        for camera in self.cameras:
            frame=camera['reader'].at(time*1000)
            matrix=camera['base']@stabilization(camera,time)@camera['scale']
            # Global source inference preserves unwarped shape; no panorama-derived class is substituted.
            for detection in infer(model,frame,image_size,confidence,classes,tile_size=0):
                projected=project_detection(detection,matrix,camera['weight'])
                if projected:candidates.append(projected)
        kept=[]
        for candidate in sorted(candidates,key=lambda d:d.score,reverse=True):
            same=next((d for d in kept if (candidate.cls==d.cls or candidate.cls in VEHICLES and d.cls in VEHICLES) and duplicate(candidate.box,d.box)),None)
            if same is None:kept.append(candidate)
            else:
                for cls,score in candidate.votes.items():same.votes[cls]=max(same.votes.get(cls,0),score)
        return kept
