"""Recover finite, *attainable* flat-floor player tracks from marker boxes.

Aim points generate proposals, never teleports. Match every unambiguous
marker against the post-update position, not a line fitted to those points.
Marker time, taps, physics tick count and the spawn clock stay separate.
"""
from bisect import bisect_right
from math import atan2, sin, cos, tau
import numpy as np

from player.movement import Motion, State, TAU
from resources import Q


def outside(p, boxes):
    """Minimal L-infinity enlargement (Q12) for any *one* box."""
    return min(max(max(a-v,v-b,0) for (a,b),v in zip(box,p)) for box in boxes)


def steering(t, x, z, grid, lead):
    # Aim at a smoothed future position still within the available clip.
    # Near the endpoint extrapolate the last *observed* local velocity.
    times=np.minimum(grid+lead,t[-1])
    offsets=np.linspace(-.2,.2,9)
    series=np.clip(times[:,None]+offsets,t[0],t[-1])
    def axis(values):
        p=np.interp(series,t,values).mean(axis=1)
        ext=np.maximum(0,grid+lead-t[-1])
        v=(values[-1]-np.interp(t[-1]-.6,t,values))/.6
        return np.rint(p+ext*v).astype(int)
    return list(zip(axis(x),axis(z)))


def propose(motion,origin,aims,ticks,wait,dx,dz,angle,start_yaw=None):
    x,_,z=origin['raw']
    bearing=origin['facing'] if start_yaw is None else start_yaw
    if bearing is None:
        raise ValueError('starting yaw required for this warp')
    state=State(x,z,bearing,0)
    turn=angle*tau/TAU
    route=[]
    for i,(x,z) in enumerate(aims):
        key=None
        if i>=wait:
            rad=atan2(x+dx-state.x,z+dz-state.z)+turn
            key=motion.touch(round(80*sin(rad)),round(80*cos(rad)))
        step=ticks if isinstance(ticks,int) else ticks[i%len(ticks)]
        if step not in (0,1,2,3):
            raise ValueError('unsupported movement tick')
        state=motion.step(state,key,step)
        route.append(state)
    return route


def mismatch(route, grid, markers, origin, start):
    worst=0
    for t,boxes in markers:
        if t<start or not boxes:
            continue
        i=bisect_right(grid,t+1e-6)-1
        p=(route[i].x,route[i].z) if i>=0 else origin['raw'][::2]
        worst=max(worst,outside(p,boxes))
    return worst


def initialize(assets,key,params):
    origins=[e for e in assets.entries[key] if e['source']==params['source']]
    if len(origins)!=1:
        raise ValueError('need unambiguous ROM warp source')
    return Motion(assets),origins[0]
