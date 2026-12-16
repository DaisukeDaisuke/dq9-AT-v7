"""Convert selected MKV frames to timestamped v7 observations. No AT input."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np

from vision.video_input import Cadence, frames
from resources import Game
from rom.rom_assets import Assets
from vision.maps import MapReader,arrow
from vision.rom_match import RomMatcher
from vision.clock import RenderClock
from vision.scene import BattleHUD


def affinity(hit, track, now):
    if now-track['t']>.25:return -1.
    if hit['species'] not in track['species']:return -1.
    d=math.dist(hit['foot'],track['foot'])
    bound=5+145*(now-track['t'])
    if d>bound:return -1.
    w,h=hit['xywh'][2:]
    u,v=track['xywh'][2:]
    scale=abs(math.log((w*h)/(u*v)))
    if scale>1.15:return -1.
    return 1.-d/bound-.20*scale


class Tracker:
    """Causal, conservative short tracks. Identity is a proposal, not a fact."""
    def __init__(self,min_frames=3,weak=.56,strong=.65):
        self.active=[]
        self.key=None
        self.counter=0
        self.frame=-1
        self.min_frames=min_frames
        self.weak,self.strong=weak,strong

    def seeds(self,key,t,previous,image):
        if key!=self.key or previous is None:return ()
        seeds=[]
        pg=cv.cvtColor(previous,cv.COLOR_BGR2GRAY)
        g=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
        for a in self.active:
            if (a['count']<2 or a['frame']!=self.frame or t-a['t']>.17
                    or a['high']<self.strong):continue
            x,y,w,h=a['xywh']
            if min(w,h)<7:continue
            # Only propose in a narrow rectangle around a trusted track.
            # No score from the prior frame enters the ROM comparison.
            x0,y0=max(2,x-16),max(2,y-13)
            x1,y1=min(254,x+w+16),min(190,y+h+13)
            patch=pg[y:y+h,x:x+w]
            if patch.std()<9:continue
            _,score,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(g[y0:y1,x0:x1],patch,cv.TM_CCOEFF_NORMED))
            if score<.53:continue
            u+=x0;v+=y0
            for du,dv in ((0,0),(-1,-1),(1,1)):
                u0,v0=u+du,v+dv
                w0,h0=w-2*du,h-2*dv
                if u0>=2 and v0>=2 and u0+w0<=254 and v0+h0<=190:
                    seeds.append((u0,v0,w0,h0))
        return seeds

    def push(self,key,t,hits):
        self.frame+=1
        if key!=self.key:
            self.active=[]
            self.key=key
        self.active=[a for a in self.active if t-a['t']<=.25]
        edges=[(s,i,j) for i,a in enumerate(self.active) for j,b in enumerate(hits)
               if (s:=affinity(b,a,t))>=0.]
        seen_i,used_j=set(),set()
        observed={}
        for _,i,j in sorted(edges,reverse=True):
            if i in seen_i or j in used_j:continue
            seen_i.add(i);used_j.add(j)
            a=self.active[i];h=hits[j]
            a.update(t=t,frame=self.frame,foot=h['foot'],xywh=h['xywh'],count=a['count']+1,
                     high=max(a['high'],h['score']),
                     independent=a['independent']+int(h.get('native_proposal',True)))
            observed[j]=a
        for j,h in enumerate(hits):
            if j in used_j:continue
            sid=h['species']
            if not isinstance(sid,int) or not h.get('native_proposal',True):continue
            self.counter+=1
            a=dict(id=self.counter,xywh=h['xywh'],foot=h['foot'],t=t,frame=self.frame,species=[sid],
                   count=1,independent=1,high=h['score'])
            self.active.append(a);observed[j]=a
        stable=[]
        for j,a in sorted(observed.items()):
            h=hits[j]
            # Two independent strong grounds, or one high-confidence
            # screenshot. Keep weaker follow-ups tagged, so the DAG can
            # opt out instead of claiming all tracking is ground truth.
            high=(h['score']>=max(.77,self.strong+.10) and h.get('native_proposal',True))
            regular=(a['count']>=self.min_frames and a['independent']>=2 and a['high']>=max(.68,self.strong))
            # Repeated dominant pigment can be reported as provisional
            # even if partial foreground degrades the whole-model score.
            colored=(a['count']>=self.min_frames+1 and a['high']>=.61)
            dual=a['count']>=self.min_frames+1 and a['independent']>=3 and a['high']>=.63 and h.get('rom_dual')
            if not high and not regular and not (colored and h.get('pigment_core')) and not dual:continue
            tag=('provisional' if h.get('appearance_path')=='pigment_only'
                 else 'strong' if h['score']>=self.strong else 'follow')
            stable.append(dict(h,track=a['id'],seen=a['count'],options=a['species'],confidence=tag))
        return stable


def observation(game,assets,path,bank,start,seconds,hz,maps=None,min_frames=3,pace=False,
                threshold=.65,raw=False,clock=False,wide=False,pigment=False,corroborate=False,stable_marker=False):
    reader=MapReader(assets,game.path,maps,stable_marker)
    battle=BattleHUD(reader.font)
    tracker=Tracker(min_frames,strong=threshold)
    # Read original bytes only; never download/fetch a trained model.
    with np.load(bank,allow_pickle=False) as data:
        available=set(int(k.split('_')[0]) for k in data['views'])
        rombank={k:data[k] for k in ('views','bounds','bgra')}
        matcher=RomMatcher(rombank,threshold)
        if pigment:
            from vision.palette import Matcher
            painter=Matcher(rombank)
    allowed={}
    epoch=time.perf_counter()
    timing=RenderClock()
    evidence=[]
    previous=None
    cadence=Cadence(start,hz)
    for t,top,bottom in frames(path,start,seconds,max(60,hz) if clock else hz):
        if clock:
            v=timing.sample(t,bottom)
            if v is not None:
                evidence.append(dict(t=v.t,change=round(v.magnitude,4),coverage=round(v.coverage,5),dark=v.dark))
        if not cadence.take(t):continue
        if pace:
            wait=epoch+t-start-time.perf_counter()
            if wait>0:time.sleep(wait)
        d=arrow(bottom)
        m=reader.read(top,t,d and d['direction'])
        key=m and m['key']
        scene=dict(kind='field') if key else (battle.read(bottom) or dict(kind='unobserved'))
        hits=[]
        scanned=False
        if key and key in game.ids:
            if key not in allowed:
                try:
                    allowed[key]={s for g in game.groups(key) for s,w in g['entries'] if w}
                except ValueError:
                    allowed[key]=set()
            screen=allowed[key]
            if screen and screen<=available:
                color=painter.scan(bottom,screen,.80)[:22] if pigment else ()
                hits=matcher.locate(bottom,screen,tracker.seeds(key,t,previous,bottom),wide,
                                    .56 if wide else None,color,corroborate)
                scanned=True
        stable=tracker.push(key,t,hits)
        previous=bottom
        row=dict(t=round(t,6),map=m,arrow=d,scanned=scanned,hits=stable,scene=scene)
        if raw: row['proposals']=hits
        if clock:row['render']=evidence;evidence=[]
        yield row


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('rom','capture','bank'):cli.add_argument(k,type=Path)
    cli.add_argument('--start',type=float,default=0)
    cli.add_argument('--seconds',type=float,required=True)
    cli.add_argument('--hz',type=float,default=15)
    cli.add_argument('--maps',nargs='+')
    cli.add_argument('--raw',action='store_true')
    cli.add_argument('--pace',action='store_true')
    cli.add_argument('--clock',action='store_true')
    cli.add_argument('--wide',action='store_true')
    cli.add_argument('--pigment',action='store_true')
    cli.add_argument('--corroborate',action='store_true')
    cli.add_argument('--stable-marker',action='store_true')
    cli.add_argument('--threshold',type=float,default=.65)
    cli.add_argument('--min-frames',type=int,default=3)
    a=cli.parse_args()
    if a.corroborate and not a.pigment:raise ValueError('corroboration needs --pigment')
    if a.min_frames<1:raise ValueError('positive track support length required')
    cv.setNumThreads(1)
    begin=time.perf_counter()
    g=Game(a.rom);assets=Assets(g.path)
    counts=Counter()
    for row in observation(g,assets,a.capture,a.bank,a.start,a.seconds,a.hz,a.maps,
                           a.min_frames,a.pace,a.threshold,a.raw,a.clock,a.wide,a.pigment,a.corroborate,a.stable_marker):
        print(json.dumps(row,separators=(',',':')),flush=True)
        counts['rows']+=1;counts['scanned']+=row['scanned']
        counts['accepted']+=len(row['hits'])
    print(json.dumps(dict(counts,wall_s=time.perf_counter()-begin)),file=sys.stderr)


if __name__=='__main__':
    main()
