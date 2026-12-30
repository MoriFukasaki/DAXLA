"""One-time parking annotation and conservative panorama minimap rendering.
No detection is run here: read the CSV from main_yolo.py.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

COLORS = {'unknown': (218, 220, 224), 'empty': (174, 226, 205), 'occupied': (173, 163, 242)}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def polygon(points, size):
    a = np.asarray(points, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError('A polygon needs at least 3 finite points')
    if (a < 0).any() or (a > 1).any():
        raise ValueError('Coordinates must be normalized to 0..1')
    a = np.round(a * np.array(size)).astype(np.int32)
    if not cv2.isContourConvex(a) or abs(cv2.contourArea(a)) < 4:
        raise ValueError('Use a convex, non-crossing polygon with nonzero area')
    return a


def validate(config):
    if not isinstance(config, dict) or config.get('version') != 1:
        raise ValueError('Unsupported minimap configuration')
    if config.get('occupancyMode','conservative') not in ('conservative','box_presence'):
        raise ValueError('Unknown occupancy mode')
    size = config['size']
    if len(size) != 2 or any(not isinstance(v, int) or v < 2 for v in size):
        raise ValueError('Invalid reference size')
    ground = config.get('ground')
    if ground:
        if len(ground) != 4:
            raise ValueError('Ground calibration needs 4 corners in TL,TR,BR,BL order')
        polygon(ground, size)
    if not isinstance(config.get('slots'), list) or len(config['slots']) > 500:
        raise ValueError('Expected a list of at most 500 parking slots')
    ids = set()
    for slot in config['slots']:
        if not isinstance(slot, dict):
            raise ValueError('Invalid slot')
        if not isinstance(slot.get('id'), str) or not slot['id'] or len(slot['id']) > 20 or not slot['id'].isascii() or slot['id'] in ids:
            raise ValueError('Slot IDs must be unique nonempty strings')
        ids.add(slot['id'])
        if slot.get('mappingAvailable', True):
            polygon(slot['polygon'], size)
        elif slot.get('confirmed') or slot.get('visible'):
            raise ValueError('Unmapped slots cannot be confirmed or visible')
        if 'mapRect' in slot:
            rect = slot['mapRect']
            if len(rect) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in rect) or not 0 <= rect[0] < rect[2] <= 1 or not 0 <= rect[1] < rect[3] <= 1:
                raise ValueError('Invalid slot map rectangle')
        for key in ('mapRow', 'mapColumn'):
            if key in slot and (type(slot[key]) is not int or not 0 <= slot[key] <= 49):
                raise ValueError('Map row/column must be integers in 0..49')
        if 'mapSpan' in slot:
            span = slot['mapSpan']
            if len(span) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in span) or not 0 <= span[0] < span[1] <= 1:
                raise ValueError('Invalid map horizontal span')
        for key in ('confirmed', 'visible'):
            if not isinstance(slot.get(key), bool):
                raise ValueError(f'{key} must be boolean')
    positions = [(slot.get('mapRow', 0), slot.get('mapColumn', i)) for i, slot in enumerate(config['slots'])]
    if len(set(positions)) != len(positions):
        raise ValueError('Two slots cannot share the same map row and column')
    for zone in config.get('mapZones', []):
        if len(zone['polygon']) != 4:
            raise ValueError('A map zone needs four corners')
        polygon(zone['polygon'], size)
        rect = zone['mapRect']
        if len(rect) != 4 or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in rect) or not (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1):
            raise ValueError('Invalid map zone rectangle')
    for zone in config.get('forbiddenZones', []):
        polygon(zone['polygon'], size)
        if not isinstance(zone.get('confirmed', False), bool):
            raise ValueError('Forbidden-zone confirmation must be boolean')
    for area in config.get('nonParkingAreas', []):
        rect = area['mapRect']
        if len(rect) != 4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in rect) or not (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1):
            raise ValueError('Invalid non-parking rectangle')
    if 'mapPanelSize' in config:
        pw, ph = config['mapPanelSize']
        if type(pw) is not int or type(ph) is not int or not (600 <= pw <= 1600 and 380 <= ph <= 1000):
            raise ValueError('Invalid map panel size')
    return config


def initialize(video, config_path, at=0):
    video = Path(video).resolve()
    c = cv2.VideoCapture(str(video))
    try:
        c.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
        ok, frame = c.read()
        if not ok:
            raise ValueError('Cannot decode reference frame')
    finally:
        c.release()
    config_path = Path(config_path)
    if config_path.exists():
        raise FileExistsError(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    reference = config_path.with_suffix('.reference.jpg')
    cv2.imwrite(str(reference), frame)
    h, w = frame.shape[:2]
    config = {'version': 1, 'size': [w, h], 'videoSha256': digest(video),
              'reference': reference.name, 'referenceSeconds': at, 'ground': None, 'slots': [],
              'videoPath': str(video), 'detectionsPath': str(video.with_name('boxes.csv')), 'allowLegacyCsv': False, 'requireTemporalDetections': True, 'occupancyMode': 'box_presence'}
    save_json(config_path, config)
    return config


class Occupancy:
    """Time-based hysteresis. Unconfirmed/unobservable regions NEVER become empty.
    Empty is an inference under user-confirmed visibility, not proof of absence.
    """
    def __init__(self, config, occupied_seconds=1., empty_seconds=3., gap_seconds=.25):
        self.config = validate(config)
        self.polys = {s['id']: polygon(s['polygon'], config['size']).astype(np.float32) for s in config['slots'] if s.get('mappingAvailable', True)}
        self.state = {s['id']: {'state': 'unknown', 'candidate': None, 'since': 0.} for s in config['slots']}
        self.occupied_seconds = occupied_seconds
        self.empty_seconds = empty_seconds
        self.gap_seconds = gap_seconds
        self.last_time = None
        self.previous = {}

    def update(self, t, detections):
        if not math.isfinite(t) or (self.last_time is not None and t < self.last_time):
            raise ValueError('Non-monotonic frame time')
        if self.config.get('occupancyMode') == 'box_presence':
            from parking_overlay import SlotMatcher, VEHICLE_NAMES
            if any('slotId' not in d for d in detections):
                detections = SlotMatcher(self.config).at(detections)
            occupied = {d.get('slotId') for d in detections if d['class'] in VEHICLE_NAMES and d.get('slotId')}
            result = {}
            for slot in self.config['slots']:
                if slot.get('treeOccluded'):
                    state = 'unknown'
                elif slot['id'] in occupied:
                    state = 'occupied'
                elif not slot.get('mappingAvailable', True) or not slot['visible']:
                    state = 'unknown'
                else:
                    state = 'empty'
                self.state[slot['id']].update(state=state,candidate=None,since=t)
                result[slot['id']] = state
            self.last_time = t
            return result
        gap = self.last_time is not None and t - self.last_time > self.gap_seconds
        result = {}
        for slot in self.config['slots']:
            p = self.polys.get(slot['id'])
            blocked, uncertain = False, False
            if slot.get('treeOccluded') or p is None or not slot['confirmed'] or gap:
                evidence = 'unknown'
            else:
                area = abs(cv2.contourArea(p))
                for d in detections:
                    x1, y1, x2, y2 = d['box']
                    anchor = ((x1+x2)/2, y2)
                    if 'slotId' in d:
                        if d['slotId'] != slot['id']:
                            if slot['id'] in d.get('slotCandidates', []) and d['class'] in ('car','motorcycle','bicycle','vehicle?','bus','truck'):
                                uncertain = True
                            continue
                    else:
                        rect = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], np.float32)
                        intersection = cv2.intersectConvexConvex(p, rect)[0]
                        cover = intersection / max(area, 1)
                        inside = cv2.pointPolygonTest(p, anchor, False) >= 0
                        if not (inside or (not self.config.get('layoutAuthoritative') and cover >= .15)):
                            continue
                    # Pedestrians and unreliable/predicted detections may obscure a slot.
                    if d['state'] != 'observed' or d['confidence'] < .35 or d['class'] not in ('car','motorcycle','bicycle'):
                        uncertain = True
                        continue
                    # A persistent stationary presence is required. Known moving tracks do not reserve a slot.
                    old = self.previous.get(d.get('id')) if d.get('id') else None
                    moving = False
                    if old and t > old[0]:
                        speed = np.linalg.norm(np.array(anchor)-old[1]) / (t-old[0]) / max(self.config['size'])
                        moving = speed > .035
                    if moving:
                        uncertain = True
                    else:
                        blocked = True
                evidence = 'occupied' if blocked else 'unknown' if uncertain or not slot['visible'] else 'empty'
            state = self.state[slot['id']]
            if evidence == 'unknown':
                state.update(state='unknown', candidate=None, since=t)
            else:
                if evidence != state['candidate']:
                    state.update(candidate=evidence, since=t)
                delay = self.occupied_seconds if evidence == 'occupied' else self.empty_seconds
                # Never retain "empty" when new occupancy evidence arrives.
                if state['state'] != evidence:
                    state['state'] = 'unknown'
                if t-state['since'] >= delay-1e-8:
                    state['state'] = evidence
            result[slot['id']] = state['state']
        self.previous = {d['id']: (t, np.array([(d['box'][0]+d['box'][2])/2,d['box'][3]]))
                         for d in detections if d.get('id') and d['state']=='observed'}
        self.last_time = t
        return result


class MapView:
    """Flat diagram. Source polygons decide occupancy; map rows/columns only affect display.
    Positions are mapped only inside configured slots/zones, never guessed in unmapped areas.
    """
    def __init__(self, config, reference):
        self.config = validate(config)
        self.w, self.h = config.get('mapPanelSize', [600, 380])
        self.area = (self.w, self.h-120)
        rw, rh = config['size']
        # Keep calibrated ground projection available for callers; it is not the schematic layout.
        if config.get('ground'):
            self.matrix = cv2.getPerspectiveTransform(polygon(config['ground'], config['size']).astype(np.float32),
                np.array([[0,0],[599,0],[599,259],[0,259]],np.float32))
        else:
            self.matrix = np.array([[599/rw,0,0],[0,259/rh,0],[0,0,1]],float)
        slots=config['slots'];rows=max((s.get('mapRow',0) for s in slots),default=0)+1
        gap=min(38,200/max(rows,1));cell_h=(248-gap*(rows-1))/rows
        self.rectangles={}
        self.regions=[]
        for i,slot in enumerate(slots):
            row=slot.get('mapRow',0);col=slot.get('mapColumn',i)
            columns=max((s.get('mapColumn',j) for j,s in enumerate(slots) if s.get('mapRow',0)==row),default=0)+1
            x1=12+576*col/columns;x2=12+576*(col+1)/columns
            if 'mapSpan' in slot:
                x1=12+576*slot['mapSpan'][0];x2=12+576*slot['mapSpan'][1]
            y1=6+row*(cell_h+gap);y2=y1+cell_h
            if 'mapRect' in slot:
                a,b,c,d=slot['mapRect'];x1,y1,x2,y2=a*self.area[0],b*self.area[1],c*self.area[0],d*self.area[1]
            rect=(x1,y1,x2,y2);self.rectangles[slot['id']]=rect
            if slot.get('mappingAvailable', True) and not slot.get('treeOccluded'):
                self.regions.append((polygon(slot['polygon'],config['size']).astype(np.float32),rect,slot['id']))
        for zone in config.get('mapZones',[]):
            x1,y1,x2,y2=zone['mapRect']
            self.regions.append((polygon(zone['polygon'],config['size']).astype(np.float32),
                                 (x1*self.area[0],y1*self.area[1],x2*self.area[0],y2*self.area[1]),None))

    def points(self, points):
        return cv2.perspectiveTransform(np.array([points],np.float32),self.matrix)[0]

    def locate(self, point, preferred=None, zones_only=False):
        for poly,rect,slot in self.regions:
            if preferred is not None and slot != preferred:continue
            if zones_only and slot is not None:continue
            if cv2.pointPolygonTest(poly,tuple(map(float,point)),False)<0:continue
            x1,y1,x2,y2=rect
            if len(poly)==4:
                # Consistent TL,TR,BR,BL order regardless of first corner clicked in editor.
                quad=np.roll(poly,-int(np.argmin(poly.sum(axis=1))),axis=0)
                if cv2.contourArea(quad,oriented=True)<0:quad=quad[[0,3,2,1]]
                matrix=cv2.getPerspectiveTransform(quad,np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],np.float32))
                q=cv2.perspectiveTransform(np.array([[point]],np.float32),matrix)[0,0]
            else:
                low=poly.min(axis=0);high=poly.max(axis=0)
                q=np.array([x1,y1])+(np.array(point)-low)/np.maximum(high-low,1)*[x2-x1,y2-y1]
            if np.isfinite(q).all():return q,slot
        return None,None

    def draw(self, states, detections=(), seconds=0, alerts=()):
        image=np.full((self.h,self.w,3),255,np.uint8)
        cv2.putText(image,'PARKING MAP',(12,22),cv2.FONT_HERSHEY_SIMPLEX,.64,(35,35,35),1)
        subtitle='Owner layout: legal bays only | approximate camera mapping' if self.config.get('layoutAuthoritative') else 'Flat layout | schematic, not metric'
        cv2.putText(image,subtitle,(12,44),cv2.FONT_HERSHEY_SIMPLEX,.4,(90,90,90),1)
        # Tree gaps are excluded regions, never empty parking bays.
        for area in self.config.get('nonParkingAreas', []):
            x1,y1,x2,y2=area['mapRect'];a=(round(x1*self.area[0]),round(y1*self.area[1])+60);b=(round(x2*self.area[0]),round(y2*self.area[1])+60)
            cv2.rectangle(image,a,b,(150,180,150),-1)
            cv2.rectangle(image,a,b,(70,100,70),1)
            for y in range(a[1]+5,b[1],10):cv2.line(image,(a[0]+2,y),(b[0]-2,min(y+5,b[1])),(100,140,100),1)
            cv2.putText(image,'TREE',(a[0]+2,(a[1]+b[1])//2),cv2.FONT_HERSHEY_SIMPLEX,.24,(40,70,40),1)
        for landmark in self.config.get('landmarks', []):
            x,y=landmark['position'];q=(round(x*self.area[0]),round(y*self.area[1])+60)
            cv2.circle(image,q,12,(150,180,150),-1);cv2.putText(image,landmark['label'],(max(0,q[0]-65),max(15,q[1]-18)),cv2.FONT_HERSHEY_SIMPLEX,.32,(50,80,50),1)
        for slot in self.config['slots']:
            x1,y1,x2,y2=self.rectangles[slot['id']]
            a=(round(x1),round(y1)+60);b=(round(x2),round(y2)+60)
            color=COLORS[states.get(slot['id'],'unknown')]
            cv2.rectangle(image,a,b,color,-1)
            cv2.rectangle(image,a,b,(45,45,45),2)
            if slot.get('treeOccluded'):
                # Canopy obscures the view but the bay remains usable.
                cv2.rectangle(image,(a[0]+2,b[1]-17),(b[0]-2,b[1]-2),(148,188,154),-1)
                cv2.putText(image,'TREE',(a[0]+3,b[1]-6),cv2.FONT_HERSHEY_SIMPLEX,.31,(32,58,34),1,cv2.LINE_AA)
            label=slot['id']+('?' if not slot['confirmed'] else '')
            scale=min(.43,max(.2,(x2-x1)/(max(len(label),1)*19)))
            (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
            cv2.putText(image,label,(round((x1+x2-tw)/2),round((y1+y2+th)/2)+60),cv2.FONT_HERSHEY_SIMPLEX,scale,(45,45,45),1,cv2.LINE_AA)
        hidden={s['id'] for s in self.config['slots'] if s.get('treeOccluded')}
        omitted=0;drawn_vehicle_slots=set()
        for d in detections:
            x1,y1,x2,y2=d['box']
            if d.get('slotId') in hidden or d.get('slotStatus') in ('ambiguous','conflict','duplicate'):omitted+=1;continue
            if d.get('projectOnMap'):
                point,_=self.locate(d['anchor'],zones_only=True)
                if point is not None:
                    center=(round(point[0]),60+round(point[1]))
                    cv2.circle(image,center,6,(45,65,240),-1,cv2.LINE_AA)
                    cv2.putText(image,d['zoneLabel'],(center[0]-9,center[1]-10),0,.41,(30,35,190),1,cv2.LINE_AA)
                else:omitted+=1
                continue
            if d.get('zonePoint'):
                x,y=d['zonePoint']
                center=(round(x*self.area[0]),60+round(y*self.area[1]))
                cv2.circle(image,center,6,(45,65,240),-1,cv2.LINE_AA)
                cv2.putText(image,d['zoneLabel'],(center[0]-13,center[1]-10),0,.41,(30,35,190),1,cv2.LINE_AA)
                continue
            q,_=self.locate(d.get('anchor',[(x1+x2)/2,y2]),preferred=d.get('slotId'),zones_only=d.get('slotStatus')=='outside')
            if d.get('slotId') and d['class'] in ('car','motorcycle','bicycle','vehicle?','bus','truck'):
                slot=d['slotId']
                if slot in drawn_vehicle_slots:continue
                drawn_vehicle_slots.add(slot)
                if d.get('slotStatus')=='adjacent':
                    a,b,c,e=self.rectangles[slot]
                    name='#'+str(d['id']) if d.get('id') else d['class']
                    scale=min(.34,(c-a-4)/max(1,cv2.getTextSize(name,0,1,1)[0][0]))
                    cv2.putText(image,name,(int(a)+2,int(e)+54),0,scale,(75,35,90),1,cv2.LINE_AA)
                x1,y1,x2,y2=self.rectangles[slot];q=np.array([(x1+x2)/2,y1+.25*(y2-y1)])
            if q is None:omitted+=1;continue
            if not (0<=q[0]<self.area[0] and 0<=q[1]<self.area[1]):omitted+=1;continue
            color=(205,125,20) if d['class']=='person' else (155,45,135)
            cv2.circle(image,(int(q[0]),int(q[1])+60),4,color,-1 if d['state']=='observed' else 1,cv2.LINE_AA)
        for event in alerts:
            q,_=self.locate(event['anchor'])
            if q is not None and 0<=q[0]<self.area[0] and 0<=q[1]<self.area[1]:
                cv2.circle(image,(int(q[0]),int(q[1])+60),8,(0,90,235),2)
        bottom=60+self.area[1]
        for i,(state,label) in enumerate([('empty','AVAILABLE'),('occupied','OCCUPIED'),('unknown','UNKNOWN')]):
            x=12+i*(self.w//3);cv2.rectangle(image,(x,bottom+13),(x+11,bottom+25),COLORS[state],-1)
            cv2.rectangle(image,(x,bottom+13),(x+11,bottom+25),(45,45,45),1)
            cv2.putText(image,f'{label}: {list(states.values()).count(state)}',(x+17,bottom+24),cv2.FONT_HERSHEY_SIMPLEX,.39,(55,55,55),1)
        cv2.putText(image,f't={seconds:.2f}s | legal bays: {len(states)} | timed alerts: {len(alerts)} | unmapped: {omitted}',(12,bottom+48),cv2.FONT_HERSHEY_SIMPLEX,.35,(80,80,80),1)
        return image


def read_detections(path, width, height, fps):
    result={}
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            index=int(row['frame']);t=float(row['seconds']);score=float(row['confidence'])
            box=list(map(float,[row[k] for k in ('x1','y1','x2','y2')]))
            if index<0 or not all(math.isfinite(v) for v in [t,score,*box]) or abs(t-index/fps)>.025:
                raise ValueError('Invalid CSV frame/time or non-finite detection')
            if not(0<=score<=1 and 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):
                raise ValueError('Detection outside video dimensions')
            d={'box':box,'class':row['class'],'confidence':score,'state':row.get('state','observed'),
               'id':row.get('track_id') or None}
            result.setdefault(index,[]).append(d)
    return result


def validate_detection_metadata(config,info,expected_frames=None,expected_fps=None):
    """Prevent accidental regression from current temporal detection to an old raw CSV."""
    if config.get('requireTemporalDetections'):
        if info.get('mode') not in ('tiled_temporal','source_projected_temporal'):
            raise ValueError('This parking configuration requires current temporal detections; raw/legacy CSV is not accepted. Run AutoBoxes/main_yolo first.')
        if not info.get('inputVideoSha256') or not isinstance(info.get('frames'),int) or info['frames']<=0:
            raise ValueError('Temporal CSV requires complete video-bound metadata')
    if expected_frames is not None and info.get('frames') is not None and info['frames']!=expected_frames:
        raise ValueError('Detection CSV covers only a different number of frames; do not use a short test clip for the full panorama')
    if expected_fps is not None and info.get('fps') is not None:
        if not math.isfinite(float(info['fps'])) or abs(float(info['fps'])-expected_fps)>.01:
            raise ValueError('Detection CSV frame rate differs from panorama')
    return info.get('mode','legacy-unverified')


def render(video, detections_path, config_path, output, allow_unverified=False, accept_scene=False, seconds=None):
    from main_yolo import ffmpeg_executable
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError('Preview seconds must be finite and positive')
    video,config_path,output=map(Path,(video,config_path,output))
    config=validate(json.loads(config_path.read_text(encoding='utf-8')))
    if digest(video)!=config['videoSha256'] and not accept_scene:
        raise ValueError('Different scene/video: review configuration, then explicitly use --accept-scene')
    metadata=Path(detections_path).with_suffix('.detection.json')
    info=json.loads(metadata.read_text(encoding='utf-8')) if metadata.exists() else {}
    if info.get('inputVideoSha256')!=digest(video) and not allow_unverified:
        raise ValueError('CSV has no matching video binding; rerun detection or explicitly allow legacy CSV with --allow-unverified-detections')
    detection_mode=validate_detection_metadata(config,info)
    print(f'Detection source: {detections_path} | mode={detection_mode}',flush=True)
    if float(info.get('startSeconds',0))!=0:
        raise ValueError('Offset detection CSV not supported: detect from start or trim video first')
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    cap=cv2.VideoCapture(str(video));encoder=None
    try:
        fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or not math.isfinite(fps) or fps<=0 or [w,h]!=config['size']:raise ValueError('Wrong reference size or unreadable video')
        source_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_frames=min(source_frames,math.ceil(seconds*fps)) if seconds is not None else source_frames
        if target_frames <= 0:raise ValueError('No readable frames for requested excerpt')
        if seconds is None:
            validate_detection_metadata(config,info,source_frames,fps)
        else:
            validate_detection_metadata(config,info,None,fps)
            if info.get('frames') is not None and not target_frames <= info['frames'] <= source_frames:
                raise ValueError('Detection CSV does not cover requested preview interval')
        if config.get('reference'):
            reference=cv2.imread(str(config_path.parent/config['reference']))
        else:
            # Portable layouts can use the validated source without shipping camera images.
            ref_cap=cv2.VideoCapture(str(video))
            try:
                ref_cap.set(cv2.CAP_PROP_POS_MSEC,1000*config.get('referenceSeconds',0))
                _,reference=ref_cap.read()
            finally:
                ref_cap.release()
        if reference is None or list(reference.shape[1::-1])!=[w,h]:raise ValueError('Missing/mismatched reference image')
        rows=read_detections(detections_path,w,h,fps)
        if seconds is not None:rows={k:v for k,v in rows.items() if k<target_frames}
        view=MapView(config,reference);engine=Occupancy(config)
        from parking_rules import ParkingRules, draw_alerts
        from parking_overlay import SlotMatcher, draw_detection_overlay
        rules=ParkingRules(config);matcher=SlotMatcher(config)
        base=view.draw({s['id']:'unknown' for s in config['slots']})
        cv2.imwrite(str(output/'map-base.png'),base)
        out_h=max(h,view.h);out_h+=(out_h%2);out_w=w+view.w;out_w+=(out_w%2)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            temp=Path(temp)
            with (temp/'encode.log').open('wb') as log, (temp/'occupancy.csv').open('w',newline='',encoding='utf-8') as file, (temp/'box-bay-links.csv').open('w',newline='',encoding='utf-8') as links_file:
                writer=csv.writer(file);writer.writerow(['frame','seconds','slot','state'])
                link_writer=csv.writer(links_file);link_writer.writerow(['frame','seconds','class','confidence','x1','y1','x2','y2','trackId','observationState','slotId','association','slotCandidates','slotState','zoneLabel','zoneId'])
                encoder=subprocess.Popen([ffmpeg_executable(),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{out_w}x{out_h}','-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(temp/'minimap.mp4')],stdin=subprocess.PIPE,stderr=log)
                n=0;drawn_boxes=0
                while n < target_frames:
                    ok,frame=cap.read()
                    if not ok:break
                    ds=matcher.at(rows.get(n,[]));states=engine.update(n/fps,ds);alerts=rules.update(n/fps,ds,n);map_image=view.draw(states,ds,n/fps,alerts)
                    drawn_boxes += draw_detection_overlay(frame,ds,states,config)
                    for d in ds:
                        link_writer.writerow([n,f'{n/fps:.3f}',d['class'],d['confidence'],*d['box'],d.get('id') or '',d['state'],d['slotId'] or '',d['slotStatus'],'|'.join(d['slotCandidates']),states.get(d['slotId'],''),d.get('zoneLabel',''),d.get('zoneId','')])
                    for event in rules.new_events:
                        evidence=frame.copy();draw_alerts(evidence,[event]);cv2.imwrite(str(output/event['evidenceImage']),evidence)
                    draw_alerts(frame,alerts)
                    canvas=np.zeros((out_h,out_w,3),np.uint8);canvas[:h,:w]=frame;canvas[:view.h,w:w+view.w]=map_image
                    encoder.stdin.write(canvas.tobytes())
                    for key,state in states.items():writer.writerow([n,f'{n/fps:.3f}',key,state])
                    if n==0 or n==min(target_frames-1,round(fps*5)):cv2.imwrite(str(output/'preview.jpg'),canvas)
                    cv2.imwrite(str(output/'map-latest.png'),map_image) if n%30==0 else None
                    n+=1
                    if n % 300 == 0:
                        print(f'Minimap: {n} frames', flush=True)
                encoder.stdin.close();rc=encoder.wait()
                if rc:raise RuntimeError((temp/'encode.log').read_text())
            if n != target_frames or (rows and max(rows)>=n):raise ValueError('Missing video frames or CSV extends past video')
            (temp/'minimap.mp4').replace(output/'minimap.mp4');(temp/'occupancy.csv').replace(output/'occupancy.csv');(temp/'box-bay-links.csv').replace(output/'box-bay-links.csv')
        save_json(output/'parking-events.json',rules.report())
        with (output/'parking-events.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['event','type','zone','firstAlertSeconds','lastSeenSeconds','status','evidenceImage'])
            for event in rules.events.values():writer.writerow([event['id'],event['type'],event['zone'],event['firstAlertSeconds'],event['lastSeenSeconds'],event['status'],event['evidenceImage']])
        save_json(output/'availability-summary.json',{'legalCapacity':len(states),'available':sum(v=='empty' for v in states.values()),'occupied':sum(v=='occupied' for v in states.values()),'unknown':sum(v=='unknown' for v in states.values()),'excludedTreeAreas':len(config.get('nonParkingAreas',[])),'states':states,'timeSeconds':(n-1)/fps})
        save_json(output/'minimap.report.json',{'frames':n,'fps':fps,'previewSeconds':seconds,'sourceFrames':source_frames,'videoSha256':digest(video),'csvSha256':digest(detections_path),
            'boundingBoxObservations':drawn_boxes,'displayMode':'bounding-boxes-and-map','occupancyMode':config.get('occupancyMode','conservative'),'vehicleBayAssignment':'one-to-one; duplicate boxes do not reserve another bay','detectionMode':detection_mode,'associationSource':'same per-frame CSV for boxes, occupancy and map','config':config,'legacyCsvOverride':allow_unverified,'acceptedDifferentScene':accept_scene,
            'limitations':['positions approximate, bottom-center box anchor','empty assumes confirmed visibility and working detector; false negatives remain possible',
            'no cross-camera identity or unique object counting','single ground plane; trees/height cause position error','draft/unobservable slots stay unknown',
            'flat rows/columns are schematic, not a surveyed map; draft slots require confirmation',
            'object dots only inside configured source slots or aisle zones; unmapped observations are not positioned']})
        print(f'MINIMAP DONE: {n} frames -> {output.resolve()}')
    finally:
        cap.release()
        if encoder is not None and encoder.poll() is None:encoder.kill();encoder.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init');init.add_argument('--video',type=Path,required=True);init.add_argument('--config',type=Path,required=True);init.add_argument('--at',type=float,default=0)
    edit=sub.add_parser('edit');edit.add_argument('--config',type=Path,required=True)
    run=sub.add_parser('render');run.add_argument('--video',type=Path,required=True);run.add_argument('--detections',type=Path,required=True);run.add_argument('--config',type=Path,required=True);run.add_argument('--output',type=Path,required=True)
    run.add_argument('--allow-unverified-detections',action='store_true');run.add_argument('--accept-scene',action='store_true');run.add_argument('--seconds',type=float,help='Explicitly render only the first N seconds; CSV must cover this interval')
    a=p.parse_args()
    if a.command=='init':initialize(a.video,a.config,a.at);print(f'Created {a.config}; next: edit --config "{a.config}"')
    elif a.command=='edit':
        from parking_editor import serve
        serve(a.config)
    else:render(a.video,a.detections,a.config,a.output,a.allow_unverified_detections,a.accept_scene,a.seconds)

if __name__=='__main__':main()
