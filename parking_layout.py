"""Extract the owner's drawn rectangular bays. No bay is inferred from parked cars."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def extract(image):
    height,width=image.shape[:2];gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    mask=cv2.inRange(gray,215,245)
    count,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    cells=[(int(x),int(y),int(w),int(h)) for x,y,w,h,area in stats[1:] if area>2000 and w>25 and h>50]
    if not cells:raise ValueError('No clear filled rectangular bays. Supply explicit slot rectangles instead.')
    groups=[]
    for cell in sorted(cells,key=lambda c:c[1]):
        for group in groups:
            if abs(np.mean([c[1] for c in group])-cell[1])<15:group.append(cell);break
        else:groups.append([cell])
    slots=[]
    for row,group in enumerate(groups):
        for col,(x,y,w,h) in enumerate(sorted(group)):
            slots.append({'id':f'{chr(65+row)}{col+1:02d}','mapRow':row,'mapColumn':col,
                'mapRect':[(x-2)/width,(y-2)/height,(x+w+2)/width,(y+h+2)/height],
                'polygon':None,'mappingAvailable':False,'mappingReviewed':False,'confirmed':False,'visible':False,
                'regionKind':'owner-approved-bay'})
    excluded=[]
    # Align the final, sparse row with the complete row directly above it.
    if len(groups)>=2:
        parent=sorted(groups[-2]);child=sorted(groups[-1]);cy=float(np.median([c[1] for c in child]));ch=float(np.median([c[3] for c in child]))
        for col,(x,y,w,h) in enumerate(parent):
            if not any(abs((a+c/2)-(x+w/2))<w*.45 for a,b,c,d in child):
                excluded.append({'id':f'TREE-{col+1:02d}','kind':'tree','mapRect':[(x-2)/width,(cy-2)/height,(x+w+2)/width,(cy+ch+2)/height]})
        # IDs retain physical columns, so tree holes cannot shift every later bay's numbering.
        for slot in slots:
            if slot['mapRow']==len(groups)-1:
                center=(slot['mapRect'][0]+slot['mapRect'][2])/2*width
                col=min(range(len(parent)),key=lambda j:abs(parent[j][0]+parent[j][2]/2-center))
                slot['mapColumn']=col;slot['id']=f'{chr(65+len(groups)-1)}{col+1:02d}'
    return {'slots':slots,'nonParkingAreas':excluded,'diagramSize':[width,height],
            'layoutAuthoritative':True,'layoutSource':'owner supplied parking diagram','mapPanelSize':[960,640]}


def bind_row(config,row,quad_pixels,visible=False):
    """Associate an owner-layout row with a camera quadrilateral, clipping offscreen bays.
    Layout is authoritative; this camera mapping remains approximate until reviewed.
    """
    slots=[s for s in config['slots'] if s['mapRow']==row]
    if not slots:raise ValueError('Missing layout row')
    left=min(s['mapRect'][0] for s in slots);right=max(s['mapRect'][2] for s in slots)
    q=np.asarray(quad_pixels,np.float32);w,h=config['size']
    frame=np.array([[0,0],[w,0],[w,h],[0,h]],np.float32)
    for slot in slots:
        t1=(slot['mapRect'][0]-left)/(right-left);t2=(slot['mapRect'][2]-left)/(right-left)
        tl=q[0]*(1-t1)+q[1]*t1;tr=q[0]*(1-t2)+q[1]*t2
        bl=q[3]*(1-t1)+q[2]*t1;br=q[3]*(1-t2)+q[2]*t2
        poly=np.array([tl,tr,br,bl],np.float32)
        area,clipped=cv2.intersectConvexConvex(poly,frame)
        if clipped is None or area<10:
            slot.update(polygon=None,mappingAvailable=False,confirmed=False,visible=False,mappingReviewed=False)
        else:
            pts=np.clip(clipped.reshape(-1,2)/[w,h],0,1)
            slot.update(polygon=pts.tolist(),mappingAvailable=True,confirmed=True,visible=visible,mappingReviewed=False)
    return config


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagram',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    image=cv2.imread(str(a.diagram))
    if image is None:raise ValueError('Cannot read diagram')
    result=extract(image);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'Imported {len(result["slots"])} legal bays, {len(result["nonParkingAreas"])} excluded tree cells')

if __name__=='__main__':main()
