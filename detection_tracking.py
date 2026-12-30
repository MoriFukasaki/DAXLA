"""Overlapping tiled inference and short, conservative temporal association."""
from dataclasses import dataclass, field
import numpy as np
import os,time

VEHICLES = {1, 2, 3, 5, 7}


def iou(a, b):
    lo = np.maximum(a[:2], b[:2]); hi = np.minimum(a[2:], b[2:])
    intersection = np.maximum(hi-lo, 0).prod()
    return float(intersection / max(1., np.maximum(a[2:]-a[:2], 0).prod()+np.maximum(b[2:]-b[:2], 0).prod()-intersection))


def duplicate(a,b):
    if iou(a,b)>.6:return True
    areas=[float(np.maximum(x[2:]-x[:2],0).prod()) for x in (a,b)]
    intersection=float(np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod())
    return min(areas)>0 and min(areas)/max(areas)>=.3 and intersection/min(areas)>.85


def tile_rectangles(width, height, size=640, overlap=.25):
    if size <= 0 or max(width, height) <= size:
        return []
    # Avoid near-duplicate rows when the image is only slightly taller than a tile.
    tw=width if width<=size*(1+overlap) else size
    th=height if height<=size*(1+overlap) else size
    def starts(length,window):
        if length<=window:return [0]
        steps=int(np.ceil((length-window)/max(1,window*(1-overlap))))
        return np.linspace(0,length-window,steps+1).round().astype(int).tolist()
    return [(x,y,min(width,x+tw),min(height,y+th)) for y in starts(height,th) for x in starts(width,tw)]


@dataclass
class Detection:
    box: np.ndarray
    score: float
    cls: int
    votes: dict = field(default_factory=dict)


def infer(model, frame, image_size, confidence, classes, tile_size=640):
    height,width = frame.shape[:2]
    candidates=[]
    passes = [(r, False) for r in [(0,0,width,height), *tile_rectangles(width,height,tile_size)]]
    # Distant rows in elevated panoramas need more pixels per vehicle.
    if tile_size >= 256 and width > tile_size and height >= tile_size // 4:
        side = tile_size // 2
        strip = min(height, max(side // 2, int(height * .35)))
        passes.extend(((x, 0, end, bottom), True)
                      for x, top, end, bottom in tile_rectangles(width, strip, side, .35) if top == 0)
    for rect, zoom in passes:
        x,y,x1,y1=rect
        started=time.monotonic()
        size=image_size if rect==(0,0,width,height) else min(image_size,int(np.ceil(max(x1-x,y1-y)/32))*32)
        if zoom:
            size=min(image_size,tile_size)
        result=model.predict(frame[y:y1,x:x1],imgsz=size,conf=confidence,classes=classes,verbose=False,device="cpu",iou=.6)[0]
        boxes=result.boxes
        if os.environ.get('DETECTION_PROFILE')=='1':print(f"tile {rect}: {len(boxes)} boxes, {time.monotonic()-started:.2f}s",flush=True)
        for box,score,cls in zip(boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy(),boxes.cls.cpu().numpy()):
            box=box.astype(float)+[x,y,x,y]
            if box[0]>=x1 or box[1]>=y1 or box[2]<=x or box[3]<=y:
                continue
            # Discard partial tile-edge detections; a neighboring tile or global pass covers the object.
            margin=3
            if ((x>0 and box[0]<x+margin) or (y>0 and box[1]<y+margin) or
                (x1<width and box[2]>x1-margin) or (y1<height and box[3]>y1-margin)):
                continue
            box[[0,2]]=np.clip(box[[0,2]],0,width-1);box[[1,3]]=np.clip(box[[1,3]],0,height-1)
            if np.min(box[2:]-box[:2])>=2:
                candidates.append(Detection(box,float(score),int(cls),{int(cls):float(score)}))
    # Cross-tile duplicate suppression. Correlated tile scores are never added as independent confidence.
    if os.environ.get("DETECTION_PROFILE")=="1":print(f"merging {len(candidates)} candidates",flush=True)
    kept=[]
    for candidate in sorted(candidates,key=lambda d:d.score,reverse=True):
        same=next((d for d in kept if (candidate.cls==d.cls or candidate.cls in VEHICLES and d.cls in VEHICLES) and duplicate(candidate.box,d.box)),None)
        if same is None: kept.append(candidate)
        else:
            for cls,score in candidate.votes.items(): same.votes[cls]=max(same.votes.get(cls,0),score)
    return kept


@dataclass
class Track:
    id: int
    box: np.ndarray
    score: float
    cls: int
    votes: dict
    hits: int=1
    missed: int=0
    observed: bool=True
    velocity: np.ndarray=field(default_factory=lambda:np.zeros(4))
    pending: int=-1
    pending_hits: int=0
    required_hits: int=2


class Tracker:
    def __init__(self,fps,threshold=.30,weak_threshold=None,weak_hits=3):
        self.threshold=threshold
        self.weak_threshold=weak_threshold
        self.weak_hits=weak_hits
        if weak_threshold is not None and (not 0 <= weak_threshold <= threshold or weak_hits < 2):
            raise ValueError('Weak-track threshold must be 0..threshold and confirmation hits >= 2')
        self.max_gap=max(0,int(fps*.15))
        self.tracks=[];self.next_id=1

    def update(self,detections):
        pairs=[]
        for index,track in enumerate(self.tracks):
            predicted=track.box+track.velocity
            for j,detection in enumerate(detections):
                if not (track.cls==detection.cls or track.cls in VEHICLES and detection.cls in VEHICLES):continue
                overlap=iou(predicted,detection.box)
                if overlap>=.25:pairs.append((overlap,index,j))
        used_tracks=set();used_detections=set()
        for _,index,j in sorted(pairs,reverse=True):
            if index in used_tracks or j in used_detections:continue
            track=self.tracks[index];detection=detections[j]
            delta=(detection.box-track.box)/(track.missed+1)
            track.velocity=.6*track.velocity+.4*delta
            track.box=.3*(track.box+track.velocity)+.7*detection.box
            track.score=.6*detection.score+.4*track.score
            track.hits+=1;track.missed=0;track.observed=True
            track.votes={c:s*.85 for c,s in track.votes.items()}
            for c,s in detection.votes.items():track.votes[c]=track.votes.get(c,0)+s
            best=max(track.votes,key=track.votes.get)
            if best!=track.cls and track.votes[best]>track.votes.get(track.cls,0)*1.4:
                track.pending_hits=track.pending_hits+1 if track.pending==best else 1;track.pending=best
                if track.pending_hits>=3:track.cls=best;track.pending_hits=0
            else:track.pending_hits=0;track.pending=-1
            used_tracks.add(index);used_detections.add(j)
        for index,track in enumerate(self.tracks):
            if index not in used_tracks:
                track.missed+=1;track.observed=False;track.box=track.box+track.velocity
        self.tracks=[t for t in self.tracks if t.missed<=self.max_gap and not (t.required_hits>2 and t.hits<t.required_hits and t.missed>0)]
        for j,detection in enumerate(detections):
            strong=detection.score>=self.threshold
            weak=self.weak_threshold is not None and detection.cls in VEHICLES and detection.score>=self.weak_threshold
            if j not in used_detections and (strong or weak):
                self.tracks.append(Track(self.next_id,detection.box.copy(),detection.score,detection.cls,dict(detection.votes),required_hits=2 if strong else self.weak_hits))
                self.next_id+=1
        # Strong births need two observations; enabled weak vehicle births need consecutive
        # observations. Scores are never boosted, and weak displayed tracks keep vehicle?.
        return [t for t in self.tracks if t.hits>=t.required_hits]


def display_class(track):
    if track.cls not in VEHICLES:return track.cls
    if track.score < .35:return -1
    votes={c:v for c,v in track.votes.items() if c in VEHICLES}
    ordered=sorted(votes.items(),key=lambda item:item[1],reverse=True)
    if ordered and (ordered[0][0]!=track.cls or len(ordered)>1 and ordered[0][1]<1.6*ordered[1][1]):return -1
    return track.cls
