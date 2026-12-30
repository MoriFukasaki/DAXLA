"""Conservative, time-based parking alerts from explicitly configured site rules.
Alerts are evidence for review, not legal determinations or license-plate identification.
"""
import math
import cv2
import numpy as np


def contour(points,size):
    return (np.asarray(points,np.float32)*np.asarray(size,np.float32)).astype(np.float32)


def overlap(a,b):
    low=np.maximum(a[:2],b[:2]);high=np.minimum(a[2:],b[2:]);inside=np.maximum(high-low,0).prod()
    return float(inside/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inside))


class ParkingRules:
    def __init__(self,config):
        self.config=config;settings=config.get('parkingRules',{})
        self.dwell=float(settings.get('dwellSeconds',10));self.gap=float(settings.get('maxGapSeconds',.6))
        self.confidence=float(settings.get('minConfidence',.4));self.margin=float(settings.get('boundaryMarginPixels',8))
        if not all(math.isfinite(v) for v in [self.dwell,self.gap,self.confidence,self.margin]) or self.dwell<=0 or self.gap<=0 or not 0<=self.confidence<=1 or self.margin<0:
            raise ValueError('Invalid parking-rule settings')
        self.zones=[(z,contour(z['polygon'],config['size'])) for z in config.get('forbiddenZones',[]) if z.get('confirmed')]
        self.bays=[(s,contour(s['polygon'],config['size'])) for s in config.get('slots',[]) if s.get('confirmed') and s.get('mappingReviewed') and s.get('mappingAvailable',True)]
        self.tracks={};self.next_id=1;self.events={};self.new_events=[];self.last=None

    def classify(self,box):
        x1,y1,x2,y2=box;anchor=((x1+x2)/2,y2)
        found=[]
        for zone,p in self.zones:
            distance=cv2.pointPolygonTest(p,tuple(map(float,anchor)),True)
            if distance>self.margin:
                found.append(('tree_zone' if zone.get('kind')=='tree' else 'no_parking_zone',zone['id'],[]))
        # Only geometrically reviewed bays may support a cross-line or outside-bay alert.
        footprint=np.array([[x1,y2-.2*(y2-y1)],[x2,y2-.2*(y2-y1)],[x2,y2],[x1,y2]],np.float32)
        area=max(1,cv2.contourArea(footprint));hits=[]
        for slot,p in self.bays:
            share=cv2.intersectConvexConvex(p,footprint)[0]/area
            if share>=.30:hits.append(slot['id'])
        if len(hits)>=2:found.append(('spans_multiple_bays','+'.join(sorted(hits)),hits))
        coverage=self.config.get('reviewedParkingCoverage')
        if coverage and coverage.get('confirmed') and self.bays:
            p=contour(coverage['polygon'],self.config['size'])
            if cv2.pointPolygonTest(p,tuple(map(float,anchor)),True)>self.margin and all(cv2.pointPolygonTest(b,tuple(map(float,anchor)),True)<-self.margin for _,b in self.bays):
                found.append(('outside_legal_bays',coverage.get('id','coverage'),[]))
        return found

    def update(self,t,detections,frame):
        if not math.isfinite(t) or (self.last is not None and t<self.last):raise ValueError('Invalid parking-rule time')
        self.last=t;self.new_events=[];used=set();active=[]
        self.tracks={key:v for key,v in self.tracks.items() if t-v['last']<=self.gap}
        eligible=[d for d in detections if d['class'] in ('car','motorcycle') and d.get('state','observed')=='observed' and d['confidence']>=self.confidence]
        for d in sorted(eligible,key=lambda x:-x['confidence']):
            box=np.asarray(d['box'],float);anchor=np.array([(box[0]+box[2])/2,box[3]])
            matches=[(overlap(box,v['box']),key) for key,v in self.tracks.items() if key not in used]
            score,key=max(matches,default=(0,None))
            if score<.4:
                key=self.next_id;self.next_id+=1
                self.tracks[key]={'box':box,'anchor':anchor,'since':t,'last':t,'observedSeconds':0.}
            track=self.tracks[key];dt=t-track['last'];radius=max(8.,(box[2]-box[0])*.10)
            if np.linalg.norm(anchor-track['anchor'])>radius:
                track.update(anchor=anchor,since=t,observedSeconds=0.)
            else:track['observedSeconds']+=min(dt,.25)
            track.update(box=box,last=t);used.add(key)
            elapsed=t-track['since']
            if elapsed<self.dwell or track['observedSeconds']<self.dwell*.8:continue
            for kind,zone,slots in self.classify(box):
                event_key=(key,kind,zone)
                if event_key not in self.events:
                    event={'id':f'PARK-{len(self.events)+1:04d}','type':kind,'zone':zone,'slots':slots,
                        'status':'suspected_violation','localTrackId':key,'stationarySinceSeconds':track['since'],
                        'firstAlertSeconds':t,'lastSeenSeconds':t,'frame':frame,'box':box.tolist(),
                        'anchor':anchor.tolist(),'confidence':float(d['confidence']),
                        'evidenceImage':f'parking-alert-{len(self.events)+1:04d}.jpg',
                        'reviewNote':'Check perspective, bay mapping and visibility before deciding a violation.'}
                    self.events[event_key]=event;self.new_events.append(dict(event))
                event=self.events[event_key];event.update(lastSeenSeconds=t,box=box.tolist(),anchor=anchor.tolist())
                active.append(dict(event))
        return active

    def report(self):
        return {'dwellSeconds':self.dwell,'eventCount':len(self.events),'events':list(self.events.values()),
            'meaning':'Suspected site parking-rule violations, not a legal determination. Local tracks are not vehicle identities.',
            'limitations':['missing detections can suppress alerts','occlusion/perspective and inaccurate bay mapping can cause false alerts',
                          'multi-bay/outside-bay rules require independently reviewed geometry','passing vehicles and predicted boxes do not create immediate parking alerts']}


def draw_alerts(frame,events):
    for e in events:
        x1,y1,x2,y2=map(lambda v:int(round(v)),e['box']);color=(0,90,235)
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
        label=e['id']+' '+e['type']+' (review)'
        cv2.putText(frame,label,(max(0,x1),max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.35,color,1,cv2.LINE_AA)
