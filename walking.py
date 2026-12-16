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


def propose(motion,origin,aims,ticks,wait,dx,dz,angle,start_yaw=None,instant_target=False):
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
        state=(motion.step(state,key,step,instant_target=True) if instant_target
               else motion.step(state,key,step))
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


def marker_clock_score(route, grid, origin, crossings, scale, bias_limit=3, jitter_s=.067, pixel_slack=2):
    """Diagnostic only: use the same pixel bias through one physical path.

    A crossing is bracketed by two video timestamps, not a game update
    observed at a precise instant. Allow an explicit render/PTS jitter and
    choose any ordered poses in those windows. A gross marker jump should
    show as a residual, not delete the path or assign a new collision.
    """
    from player.movement import q
    from bisect import bisect_left
    if scale<=0 or bias_limit<0 or jitter_s<0 or pixel_slack<0:
        raise ValueError('invalid marker clock calibration')
    points=[tuple(q(raw,scale) for raw in origin['raw'][::2])]
    points.extend((q(p.x,scale),q(p.z,scale)) for p in route)
    offsets=[(x,z) for x in range(-bias_limit,bias_limit+1)
                   for z in range(-bias_limit,bias_limit+1)]
    bad=[0]*len(offsets)

    def possible(t,cell):
        lo=bisect_left(grid,t-jitter_s)-1
        hi=bisect_right(grid,t+jitter_s)-1
        return [(i,cell[0]-points[i+1][0],cell[1]-points[i+1][1]) for i in range(lo,hi+1)]

    for start,end,old,new in crossings:
        if start>end:raise ValueError('reversed marker interval')
        enter,leave=possible(start,old),possible(end,new)
        for i,(x,z) in enumerate(offsets):
            first=next((j for j,dx,dz in enter if abs(dx-x)<=pixel_slack and abs(dz-z)<=pixel_slack),None)
            if first is None or not any(j>=first and abs(dx-x)<=pixel_slack and abs(dz-z)<=pixel_slack
                                        for j,dx,dz in leave):
                bad[i]+=1
    least=min(bad)
    return [p for p,b in zip(offsets,bad) if b==least],least


def initialize(assets,key,params):
    origins=[e for e in assets.entries[key] if e['source']==params['source']]
    if len(origins)!=1:
        raise ValueError('need unambiguous ROM warp source')
    return Motion(assets),origins[0]


def arrow_track(motion,origin,grid,aims,signals,ticks,wait,dx,dz,angle,start_yaw,
                max_gap=.18,xscale=1.,offset=0.,weight=.5,instant_target=False):
    """Causal control samples + marker-aim fallback across missing arrow.

    An arrow indicates desired touch bearing, not the current turn direction.
    The physical route still has to pass the same marker domains. Recent
    missing arrow is not assumed release (could be obscured).
    """
    ts=[row[0] for row in signals]
    x,_,z=origin['raw']
    bearing=origin['facing'] if start_yaw is None else start_yaw
    if bearing is None:
        raise ValueError('starting yaw required for this warp')
    state=State(x,z,bearing,0)
    turn=angle*tau/TAU
    out=[]
    for i,when in enumerate(grid):
        x,z=aims[i]
        j=bisect_right(ts,when+offset)-1
        key=None
        if i>=wait:
            ax,az=x+dx-state.x,z+dz-state.z
            if j>=0 and when+offset-ts[j]<=max_gap:
                v=signals[j][1]
                mx,mz=v[0]*xscale,v[1]
                length=max(1,(ax*ax+az*az)**.5)
                norm=(mx*mx+mz*mz)**.5
                ax,az=(1-weight)*ax/length+weight*mx/norm,(1-weight)*az/length+weight*mz/norm
            rad=atan2(ax,az)+turn
            key=motion.touch(round(80*sin(rad)),round(80*cos(rad)))
        step=ticks if isinstance(ticks,int) else ticks[i%len(ticks)]
        if step not in (0,1,2,3):raise ValueError('unsupported movement tick')
        state=(motion.step(state,key,step,instant_target=True) if instant_target
               else motion.step(state,key,step))
        out.append(state)
    return out
