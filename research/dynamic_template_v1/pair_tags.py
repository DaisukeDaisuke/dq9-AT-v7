"""Private separated ROM-render pair scoring. A silhouette mask is computed
from actual rendered colour changes, not by drawing a new level model.
Visibility labels are withheld if body attribution is not unambiguous.
No mixture of test and train. dt alignment is configurable for sensitivity.
"""
from collections import Counter
from pathlib import Path
import argparse,math,json
import cv2 as cv
import numpy as np
from replay_score import reference
from lens import project
from resources import Q

def candidates(row):
    yaw,ground,slots=reference(row)
    records=[]
    for (s,x,y),a in zip(ground,slots):
        # Controllable camera and ground ref estimate; don't mark an offscreen
        # visible part as absent, and don't convert an invisible slot to empty.
        records.append(dict(a,species=s,root=[float(x),float(y)],yaw_view=yaw))
    return records

def attribute(mask,row):
    actors=candidates(row)
    mask=mask.astype(bool)
    ink=mask.astype('uint8')
    nx, component, stats, centers=cv.connectedComponentsWithStats(cv.morphologyEx(
        ink,cv.MORPH_CLOSE,np.ones((3,3),np.uint8)),8)
    assignments={}
    ambiguous=[]
    for i in range(1,nx):
        x,y,w,h,n=stats[i]
        if n<10 or (w>92 or h>84):continue
        cx,cy=centers[i]
        # Attribute visible torso plus potentially detached shadow.
        # Guard against map-wide diffs and near-duplicate provisional actors.
        pool=[]
        for j,a in enumerate(actors):
            u,v=a['root']
            if not x-15<=u<=x+w+15 or not y-14<=v<=y+h+47:continue
            dx=abs(u-cx)/max(8,.55*w+7)
            dy=min(abs(y+h-v),.50*abs(cy-v))/19.
            if dx<1.52 and dy<1.45:pool.append((dx+.68*dy,j))
        if not pool:continue
        pool.sort()
        if len(pool)>1 and pool[1][0]-pool[0][0]<.43:
            ambiguous.extend(j for _,j in pool);continue
        assignments.setdefault(pool[0][1],[]).append(i)
    records=[]
    for j,a in enumerate(actors):
        ids=assignments.get(j)
        if not ids:continue
        own=mask & np.isin(component,ids)
        pix=int(own.sum())
        if pix<23 or (j in ambiguous and pix<120):continue
        ys,xs=np.where(own)
        u,v=a['root']
        if not (min(xs)-14<=u<=max(xs)+14 and min(ys)-12<=v<=max(ys)+38):continue
        records.append(dict(a,visible_pixels=pix,body_bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],
                            inspect=bool(j in ambiguous)))
    return records

def samples(path,lag=4):
    oracle=[json.loads(q)for q in (path/'oracle.jsonl').open()]
    cap=cv.VideoCapture(str(path/'footage.avi'))
    masks=cv.VideoCapture(str(path/'masks.avi'))
    n=0
    try:
        for i,row in enumerate(oracle[4::4],1):
            ok,top=cap.read();got,mask=masks.read()
            if not ok or not got:raise ValueError('recording length mismatch')
            if i*4!=row['frame']:raise ValueError('frame alignment')
            prior=oracle[i*4-lag]
            mask=mask[...,0]>=128
            reliable=(not row.get('restore_warmup') and bool(row.get('logic_agrees')) and bool(0<=row.get('changed_bottom_pixels',-1)<=11000)
                      and not row.get('top_mismatch') and prior.get('map')in (20005,20006,7402) and prior['map']==row['map']
                      and len(top)==384)
            bodies=attribute(mask,prior)if reliable else []
            yields=dict(frame=i*4,render_align=lag,raw=prior,pair=row,reliable=reliable,actors=bodies)
            n+=1
            yield top,mask,yields
        if cap.read()[0] or masks.read()[0]:raise ValueError('recording length mismatch')
    finally:
        cap.release();masks.release()

def tally(path,lag=4,dump=None):
    tab=Counter();species=Counter();maps=Counter();slots=set()
    frame_log=[]
    for img,mask,y in samples(path,lag):
        row=y['raw'];prior=y['pair'];key=row.get('map')
        tab['samples']+=1
        tab['agree_logic']+=int(bool(prior.get('logic_agrees')))
        tab['agree_top_given_logic']+=int(bool(prior.get('logic_agrees'))and not prior.get('top_mismatch'))
        tab['reliable']+=int(y['reliable']);maps[key]+=int(y['reliable'])
        if not y['reliable']:continue
        pix=int(mask.sum())
        tab['positive_mask']+=int(pix>0)
        tab['mask_assigned']+=int(bool(y['actors']))
        tab['pixels']+=pix
        tab['label_count']+=len(y['actors'])
        tab['ambig_actors_in_positive']+=sum(a['inspect']for a in y['actors'])
        for a in y['actors']:species[a['species']]+=1
        if dump:frame_log.append(dict(frame=y['frame'],map=key,actors=y['actors'],players=row.get('xyz')))
    if dump:
        with dump.open('x',encoding='utf-8')as fp:
            for r in frame_log:print(json.dumps(r,separators=(',',':')),file=fp)
    return dict(counts=dict(tab),species=dict(species),maps=dict(maps))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recordings',type=Path,nargs='+')
    p.add_argument('--lag',type=int,choices=range(7),default=4)
    p.add_argument('--dump',type=Path)
    args=p.parse_args();cv.setNumThreads(1)
    if args.dump and len(args.recordings)!=1:p.error('--dump requires one recording')
    print(json.dumps({x.name:tally(x,args.lag,args.dump)for x in args.recordings},indent=2))
