"""One association shared by bounding boxes, bay occupancy, map dots and CSV audit."""
import cv2
import numpy as np

VEHICLE_NAMES={'car','motorcycle','bicycle','vehicle?','bus','truck'}


def maximum_assignment(scores):
    """Maximum-weight one-to-one assignment; zero-score dummy columns allow unmatched cars.
    Hungarian algorithm for rows <= columns. No scipy dependency.
    """
    scores=np.asarray(scores,float)
    n,m=scores.shape
    if n==0:return []
    cost=np.concatenate([-scores,np.zeros((n,n))],axis=1)
    cost[:,:m][scores<=0]=1e6
    cols=cost.shape[1];u=np.zeros(n+1);v=np.zeros(cols+1);owner=np.zeros(cols+1,int);way=np.zeros(cols+1,int)
    for i in range(1,n+1):
        owner[0]=i;j0=0;best=np.full(cols+1,np.inf);used=np.zeros(cols+1,bool)
        while True:
            used[j0]=True;i0=owner[j0];delta=np.inf;j1=0
            for j in range(1,cols+1):
                if used[j]:continue
                cur=cost[i0-1,j-1]-u[i0]-v[j]
                if cur<best[j]:best[j]=cur;way[j]=j0
                if best[j]<delta:delta=best[j];j1=j
            for j in range(cols+1):
                if used[j]:u[owner[j]]+=delta;v[j]-=delta
                else:best[j]-=delta
            j0=j1
            if owner[j0]==0:break
        while True:
            j1=way[j0];owner[j0]=owner[j1];j0=j1
            if j0==0:break
    result=[None]*n
    for j in range(1,cols+1):
        if owner[j] and j<=m and scores[owner[j]-1,j-1]>0:result[owner[j]-1]=j-1
    return result


def same_vehicle_box(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    low=np.maximum(a[:2],b[:2]);high=np.minimum(a[2:],b[2:]);inter=np.maximum(high-low,0).prod()
    union=np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter
    center_distance=np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)
    scale=min(np.linalg.norm(a[2:]-a[:2]),np.linalg.norm(b[2:]-b[:2]))
    return inter/max(union,1)>.70 and center_distance<.18*scale


class SlotMatcher:
    def __init__(self,config):
        self.simple=config.get('occupancyMode')=='box_presence'
        self.size=config['size'];self.margin=float(config.get('slotBoundaryMarginPixels',2.))
        self.slots=[(s['id'],np.round(np.array(s['polygon'])*self.size).astype(np.float32))
                    for s in config['slots'] if not s.get('treeOccluded') and s.get('mappingAvailable',True) and (s.get('confirmed') or self.simple)]
        self.previous_slots={}
        self.marked_zones=[(z,np.asarray(z['polygon'],np.float32)*np.asarray(self.size,np.float32))
                           for z in config.get('forbiddenZones',[]) if z.get('confirmed') and z.get('overlayLabel')]
        self.positions={s['id']:(s.get('mapRow'),s.get('mapColumn')) for s in config['slots']
                        if config.get('adjacentVehicleLabels') and 'mapColumn' in s}
        self.bounds={key:(p[:,0].min(),p[:,1].min(),p[:,0].max(),p[:,1].max()) for key,p in self.slots}

    def associate(self,detection):
        d=dict(detection);x1,y1,x2,y2=d['box'];anchor=((x1+x2)/2,y2)
        if d['class'] in VEHICLE_NAMES:
            for zone,poly in self.marked_zones:
                if cv2.pointPolygonTest(poly,tuple(map(float,anchor)),False)>=0:
                    d.update(slotId=None,slotStatus='prohibited',slotCandidates=[],slotScores={},
                             anchor=list(anchor),zoneLabel=zone['overlayLabel'],zonePoint=zone.get('mapPoint'),
                             zoneId=zone['id'],projectOnMap=zone.get('projectOnMap',False))
                    return d
        footprint=np.array([[x1,y2-.25*(y2-y1)],[x2,y2-.25*(y2-y1)],[x2,y2],[x1,y2]],np.float32)
        area=max(1,cv2.contourArea(footprint));inside=[];candidates=[];simple_matches=[];scores={}
        for slot,p in self.slots:
            a,b,c,e=self.bounds[slot]
            if x2<a-self.margin or x1>c+self.margin or y2<b-self.margin or y2-.25*(y2-y1)>e+self.margin:continue
            distance=cv2.pointPolygonTest(p,tuple(map(float,anchor)),True)
            coverage=cv2.intersectConvexConvex(p,footprint)[0]/area
            if self.simple and (distance>=0 or coverage>=.20):
                center=np.mean(p,axis=0);diagonal=max(1.,np.linalg.norm(p.max(axis=0)-p.min(axis=0)))
                proximity=max(0.,1-np.linalg.norm(np.array(anchor)-center)/diagonal)
                prior=.08 if d.get('id') and self.previous_slots.get(d['id'])==slot else 0.
                scores[slot]=.75*coverage+.35*int(distance>=0)+.15*proximity+prior
                simple_matches.append(((int(distance>=0),coverage,distance),slot))
            if distance>=0:inside.append((slot,distance))
            if distance>=-self.margin or coverage>=.20:candidates.append(slot)
        if self.simple:
            slot=max(simple_matches,key=lambda v:v[0])[1] if simple_matches else None
            d.update(slotId=slot,slotStatus='assigned' if slot else 'outside',slotCandidates=list(scores),slotScores=scores,anchor=list(anchor))
            return d
        # Do not guess across a shared line or overlapping uncertain camera polygons.
        confident=[(slot,dist) for slot,dist in inside if dist>self.margin]
        if len(confident)==1 and len(inside)==1:
            slot=confident[0][0];status='assigned'
        elif inside or candidates:
            slot=None;status='ambiguous'
        else:
            slot=None;status='outside'
        d.update(slotId=slot,slotStatus=status,slotCandidates=sorted(set(candidates)),anchor=list(anchor))
        return d

    def at(self,detections):
        linked=[self.associate(d) for d in detections]
        if self.simple:
            vehicles=[i for i,d in enumerate(linked) if d['class'] in VEHICLE_NAMES and d['slotStatus']!='prohibited']
            representatives=[]
            for i in sorted(vehicles,key=lambda i:(linked[i].get('state')!='observed',-linked[i]['confidence'])):
                duplicate=next((j for j in representatives if same_vehicle_box(linked[i]['box'],linked[j]['box'])),None)
                if duplicate is None:representatives.append(i)
                else:linked[i].update(slotId=None,slotStatus='duplicate',duplicateOf=linked[duplicate].get('id') or str(duplicate))
            slot_ids=[s[0] for s in self.slots]
            scores=np.array([[linked[i]['slotScores'].get(slot,0) for slot in slot_ids] for i in representatives],float)
            if representatives:
                for i,j in zip(representatives,maximum_assignment(scores)):
                    linked[i]['slotId']=slot_ids[j] if j is not None else None
                    linked[i]['slotStatus']='assigned' if j is not None else 'conflict' if linked[i]['slotCandidates'] else 'outside'
            # Use only unclaimed neighbors touched by the vehicle's lower edge.
            if self.positions:
                taken={d['slotId'] for d in linked if d['slotId']}
                for i in representatives:
                    d=linked[i]
                    if d['slotStatus']!='conflict' or d.get('state')=='predicted':continue
                    left,top,right,bottom=d['box']
                    foot=np.float32([[left,bottom-.25*(bottom-top)],[right,bottom-.25*(bottom-top)],
                                     [right,bottom],[left,bottom]])
                    options=[]
                    for key,poly in self.slots:
                        if key in taken or key not in self.positions:continue
                        row,col=self.positions[key]
                        if not any(self.positions.get(k) in ((row,col-1),(row,col+1)) for k in d['slotCandidates']):continue
                        share=cv2.intersectConvexConvex(poly,foot)[0]/max(1.,cv2.contourArea(foot))
                        if share>=.08:options.append((share,key))
                    if options:
                        _,key=max(options)
                        taken.add(key)
                        d['slotCandidates'].append(key)
                        d.update(slotId=key,slotStatus='adjacent')
            self.previous_slots={d['id']:d['slotId'] for d in linked if d.get('id') and d['slotId'] and d['class'] in VEHICLE_NAMES}
            return linked
        groups={}
        for d in linked:
            if d['slotId'] and d['class']=='car' and d.get('state','observed')=='observed':
                groups.setdefault(d['slotId'],[]).append(d)
        # Two distinct car boxes assigned to one car bay may indicate inaccurate camera
        # boundaries or a true parking conflict. Do not silently present both as a precise match.
        for slot,items in groups.items():
            distinct=False
            for i,a in enumerate(items):
                for b in items[i+1:]:
                    pa=np.array(a['box']);pb=np.array(b['box']);low=np.maximum(pa[:2],pb[:2]);high=np.minimum(pa[2:],pb[2:])
                    area=np.maximum(high-low,0).prod();union=np.prod(pa[2:]-pa[:2])+np.prod(pb[2:]-pb[:2])-area
                    if area/max(union,1)<.35:distinct=True
            if distinct:
                for d in items:d.update(slotId=None,slotStatus='conflict',slotConflictId=slot,slotCandidates=sorted(set(d['slotCandidates']+[slot])))
        return linked


def dashed_rectangle(frame,a,b,color):
    x1,y1=a;x2,y2=b
    for x in range(x1,x2,12):
        cv2.line(frame,(x,y1),(min(x+6,x2),y1),color,1);cv2.line(frame,(x,y2),(min(x+6,x2),y2),color,1)
    for y in range(y1,y2,12):
        cv2.line(frame,(x1,y),(x1,min(y+6,y2)),color,1);cv2.line(frame,(x2,y),(x2,min(y+6,y2)),color,1)


def draw_detection_overlay(frame,detections,states,config):
    from minimap import COLORS
    h,w=frame.shape[:2]
    # A vacant bay is a region outline, never a fabricated vehicle bounding box.
    for slot in config['slots']:
        if states.get(slot['id'])!='empty' or not slot.get('mappingAvailable',True):continue
        p=np.round(np.array(slot['polygon'])*[w,h]).astype(np.int32)
        cv2.polylines(frame,[p],True,(50,175,80),1,cv2.LINE_AA)
        center=p.mean(axis=0).astype(int)
        cv2.putText(frame,slot['id']+' FREE',tuple(center),cv2.FONT_HERSHEY_SIMPLEX,.34,(35,130,45),1,cv2.LINE_AA)
    drawn=0
    for d in detections:
        if d.get('slotStatus')=='duplicate' or (d.get('slotStatus')=='conflict' and d.get('state')=='predicted'):
            continue
        drawn+=1
        x1,y1,x2,y2=map(lambda v:int(round(v)),d['box'])
        x1,x2=np.clip([x1,x2],0,w-1);y1,y2=np.clip([y1,y2],0,h-1)
        if x2<=x1 or y2<=y1:continue
        vehicle=d['class'] in VEHICLE_NAMES;slot=d.get('slotId');state=states.get(slot,'unknown')
        reliable=config.get('occupancyMode')=='box_presence' or (d.get('state','observed')=='observed' and d['confidence']>=.35 and d['class']!='vehicle?')
        color=COLORS['occupied'] if vehicle and state=='occupied' and reliable else (40,195,230) if vehicle else (80,220,80)
        if d.get('zoneLabel'):color=(45,65,240)
        small=y2-y1<55
        if d.get('state','observed')=='observed':cv2.rectangle(frame,(x1,y1),(x2,y2),color,1 if small else 2,cv2.LINE_AA)
        else:dashed_rectangle(frame,(x1,y1),(x2,y2),color)
        label=slot or ('DUP' if d.get('slotStatus')=='duplicate' else 'BAY?' if d.get('slotStatus') in ('ambiguous','conflict') else 'NO BAY')
        if d.get('slotStatus')=='adjacent':label+=f" #{d.get('id') or d['class']}"
        if d.get('zoneLabel'):label=d['zoneLabel']
        if not vehicle:label=d['class']
        if d.get('state','observed')!='observed':label+=' pred'
        if small and slot:
            # Separate overlapping distant boxes by centering the bay tag on its own car.
            x_label=(x1+x2)//2-13
        else:
            x_label=x1
        scale=.38;(tw,th),baseline=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        tx=max(0,min(x_label,w-tw-5));top=max(0,y1-th-baseline-4)
        cv2.rectangle(frame,(tx,top),(min(w-1,tx+tw+5),top+th+baseline+4),color,-1)
        cv2.putText(frame,label,(tx+2,top+th+1),cv2.FONT_HERSHEY_SIMPLEX,scale,(25,25,25),1,cv2.LINE_AA)
        detail=f"{d['class']} {d['confidence']:.2f}"
        if not small:cv2.putText(frame,detail,(x1+2,max(9,y2-3)),cv2.FONT_HERSHEY_SIMPLEX,.29,color,1,cv2.LINE_AA)
        anchor=tuple(np.clip(np.round(d.get('anchor',[(x1+x2)/2,y2])).astype(int),[0,0],[w-1,h-1]))
        cv2.circle(frame,anchor,2,color,-1,cv2.LINE_AA)
    return drawn
