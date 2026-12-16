"""Clock evidence from rendered changes, distinct from the game's timers."""
from dataclasses import dataclass
from bisect import bisect_right
import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Scan:
    t: float
    magnitude: float
    coverage: float
    dark: bool


class RenderClock:
    def __init__(self):
        self.previous=None

    def sample(self,t,bottom):
        roi=cv.cvtColor(bottom[42:150,23:207],cv.COLOR_BGR2GRAY)
        dark=bool(roi.mean()<14 or roi.std()<5)
        out=None
        if self.previous is not None:
            delta=cv.absdiff(roi,self.previous)
            out=Scan(t,float(delta.mean()),float((delta>3).mean()),dark)
        self.previous=roi
        return out


def from_records(records,threshold=.7,coverage=.11):
    for s in records:
        if not s['dark'] and s['change']>=threshold and s['coverage']>=coverage:
            yield s['t']


def make_updates(rendered,start,cut,normal=33,lead=0,insert=70):
    """Conservative display-driven proposal, not a proof of executed updates.

    At a long unchanged image insert nominal steps (stationary or obscured).
    Differential changes one video frame apart may be codec noise; a caller
    should run other clock hypotheses as well. Shift effective delta by lead
    updates to account for render order (0 or 1 are useful sensitivity cases).
    """
    if not 21<=normal<=40 or lead not in (0,1) or insert<normal:raise ValueError('unsupported clock settings')
    bounds=[]
    last=start
    for render in rendered:
        if render>cut:break
        if render-last<.010:continue
        while (render-last)*1000>insert:
            last+=normal/1000
            bounds.append((last,normal,2))
        delta=render-last
        ticks=min(3,max(1,round(delta*60)))
        ms=max(1,min(50,round(delta*1000)))
        bounds.append((render,ms,ticks))
        last=render
    while last+normal/1000<=cut+1e-7:
        last+=normal/1000
        bounds.append((last,normal,2))
    if not bounds:return []
    if lead:
        return [(t,normal if i==0 else bounds[i-1][1],2 if i==0 else bounds[i-1][2])
                for i,(t,_,_) in enumerate(bounds)]
    return bounds
