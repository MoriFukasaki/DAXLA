"""Propose parking-position rows from recurring stationary vehicle detections.
This does not infer hidden/empty painted parking bays. Absence stays UNKNOWN.
"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from minimap import digest, initialize, save_json, validate


def iou(a,b):
    x1,y1=np.maximum(a[:2],b[:2]);x2,y2=np.minimum(a[2:],b[2:])
    intersection=max(0,x2-x1)*max(0,y2-y1)
    return intersection/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def propose(rows,width,height,fps,row_count=None,min_support=.30,total_frames=None):
    samples={}
    for r in rows:
        frame=int(r['frame'])
        if frame % max(1,round(fps)) != 0:continue
        if r['class'] != 'car' or float(r['confidence'])<.25 or r.get('state','observed')!='observed':continue
        box=np.array([float(r[k]) for k in ['x1','y1','x2','y2']])
        if not np.isfinite(box).all() or box[2]-box[0]<18 or box[3]-box[1]<18:continue
        samples.setdefault(frame,[]).append((box,float(r['confidence'])))
    bins=(max(0,total_frames-1) if total_frames is not None else max((int(r['frame']) for r in rows),default=0))//max(1,round(fps))+1
    clusters=[]
    for frame,ds in sorted(samples.items()):
        used=set()
        for box,score in sorted(ds,key=lambda d:-d[1]):
            matches=[(iou(box,np.median(c['boxes'],axis=0)),i) for i,c in enumerate(clusters) if i not in used]
            value,index=max(matches,default=(0,-1))
            if value>.45:
                c=clusters[index];c['boxes'].append(box);c['scores'].append(score);c['frames'].add(frame);used.add(index)
            else:
                clusters.append({'boxes':[box],'scores':[score],'frames':{frame}});used.add(len(clusters)-1)
    accepted=[]
    for c in clusters:
        box=np.median(c['boxes'],axis=0);support=len(c['frames'])/bins
        centers=np.array([(b[:2]+b[2:])/2 for b in c['boxes']])
        jitter=float(np.max(np.std(centers,axis=0)/np.maximum(box[2:]-box[:2],1)))
        if support>=min_support and len(c['frames'])>=3 and jitter<.12 and np.median(c['scores'])>=.30:
            item={'box':box.tolist(),'support':support,'samples':len(c['frames']),'scoreMedian':float(np.median(c['scores'])),'jitter':jitter}
            accepted.append(item)
    # Suppress duplicate static proposals without deleting distinct neighboring cars.
    unique=[]
    for item in sorted(accepted,key=lambda x:(-x['support'],-x['scoreMedian'])):
        if all(iou(np.array(item['box']),np.array(other['box']))<.45 for other in unique):unique.append(item)
    if not unique:raise ValueError('No recurring stationary vehicles: keep manual annotation or supply longer usable detections')
    ys=np.array([(b['box'][1]+b['box'][3])/2 for b in unique])
    if row_count is None:
        # Large vertical gaps identify separate rows; this is a layout heuristic, not a 3D survey.
        ordered=np.sort(ys);threshold=max(height*.10,np.median([x['box'][3]-x['box'][1] for x in unique])*.6)
        row_count=min(4,1+int(np.sum(np.diff(ordered)>threshold)))
    row_count=min(row_count,len(unique));centers=np.quantile(ys,np.linspace(0,1,row_count))
    labels=np.zeros(len(ys),int)
    for _ in range(30):
        labels=np.argmin(abs(ys[:,None]-centers[None,:]),axis=1)
        new=np.array([ys[labels==i].mean() if np.any(labels==i) else centers[i] for i in range(row_count)])
        if np.allclose(new,centers):break
        centers=new
    order={old:new for new,old in enumerate(np.argsort(centers))}
    slots=[]
    for row in range(row_count):
        selected=sorted([x for i,x in enumerate(unique) if order[labels[i]]==row],key=lambda x:x['box'][0])
        for col,item in enumerate(selected):
            x1,y1,x2,y2=item['box']
            slots.append({'id':f'{chr(65+row)}{col+1:02d}',
                'polygon':[[x1/width,y1/height],[x2/width,y1/height],[x2/width,y2/height],[x1/width,y2/height]],
                'mapRow':row,'mapColumn':col,'confirmed':True,'visible':False,
                'regionKind':'estimated-vehicle-position','proposalEvidence':item,
                'reviewNote':'Recurring vehicle position, NOT a surveyed painted bay. Positive detections can mark occupied; absence cannot mark empty.'})
    return slots


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--detections',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--rows',type=int);p.add_argument('--min-support',type=float,default=.30)
    a=p.parse_args()
    if a.rows is not None and not 1<=a.rows<=10:p.error('rows must be 1..10')
    if not 0<a.min_support<=1:p.error('min-support must be 0..1')
    c=cv2.VideoCapture(str(a.video));fps=c.get(cv2.CAP_PROP_FPS);w=int(c.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT));total=int(c.get(cv2.CAP_PROP_FRAME_COUNT));c.release()
    if fps<=0 or w<=0 or h<=0:raise ValueError('Unreadable source')
    with a.detections.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    from minimap import read_detections
    read_detections(a.detections,w,h,fps)
    slots=propose(rows,w,h,fps,a.rows,a.min_support,total)
    config=initialize(a.video,a.config)
    config.update(slots=slots,detectionsPath=str(a.detections.resolve()),allowLegacyCsv=False,
        notes='Automatically estimated recurring vehicle positions; not complete painted parking-bay inventory. Unseen spaces are not invented.')
    save_json(a.config,validate(config))
    print(f'Proposed {len(slots)} recurring positions in {len(set(s["mapRow"] for s in slots))} rows: {a.config}')

if __name__=='__main__':main()
