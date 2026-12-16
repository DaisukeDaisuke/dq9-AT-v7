"""Optional geometric strengthening via minimum path cover in a contact DAG.

It is NOT safe to turn a tracking algorithm's best split into multiple births.
Even missing every intermediate frame, a physically possible link must remain.
"""
import math
from collections import defaultdict


def separation(a, b):
    if a is None or b is None:
        return 0.0
    return min(math.hypot(*(max(lo-hi2,lo2-hi,0)
                            for (lo,hi),(lo2,hi2) in zip(x,y)))
               for x in a for y in b)


def world(rect, markers, calibration):
    """Input: ppu intervals, pixel baseline and world-unit residual."""
    if not markers or rect is None:
        return None
    x,y,w,h = rect
    out = []
    tx=x+w/2-calibration['anchor'][0]
    tz=y+h-calibration['anchor'][1]
    tilt=calibration.get('tilt',[0.,0.])
    denom=[1.-a*tz for a in tilt]
    if min(denom)<=.25 or len(denom)!=2:
        raise ValueError('camera tilt singular or invalid at sample')
    for box in markers:
        pair = []
        for limits, d, k in zip(box, [tx,tz], ('x','z')):
            p, q = calibration[k]
            if not 0 < p <= q:
                raise ValueError('positive pixels/unit interval required')
            shifts=[d/u/f for f in denom for u in (p,q)]
            error = calibration['error']
            if error < 0:
                raise ValueError('negative world residual')
            pair.append((limits[0]/4096+min(shifts)-error,
                         limits[1]/4096+max(shifts)+error))
        out.append(pair)
    return out


def cover(tracks, speed, slack=0):
    """N - cardinality of maximum bipartite matching; each match saves one birth."""
    ordered = sorted(tracks, key=lambda t:t[0])
    links = [[] for _ in ordered]
    for j,(t,b) in enumerate(ordered):
        for i in range(j-1,-1,-1):
            u,a = ordered[i]
            if u < t and separation(a,b) <= (t-u)*speed+slack:
                links[j].append(i)
    matched = {}

    def assign(j, seen):
        for i in links[j]:
            if i in seen:
                continue
            seen.add(i)
            if i not in matched or assign(matched[i],seen):
                matched[i] = j
                return True
        return False

    for j in range(len(ordered)):
        assign(j,set())
    return len(ordered)-len(matched)


def minima(samples, calibration):
    by_species = defaultdict(list)
    speed = calibration['max_per_second']
    if speed < 0:
        raise ValueError('negative travel bound')
    for row in samples:
        for i, box in enumerate(row['boxes']):
            if len(box)!=1:
                continue
            rect = row['xywh'][i] if 'xywh' in row else None
            domain = world(rect,row.get('xz'),calibration)
            by_species[box[0]].append((row['t'],domain))
    result={}
    for s,items in by_species.items():
        limit=calibration.get('by_species',{}).get(str(s),speed)
        slack=calibration.get('travel_slack',0)
        if limit<0 or slack<0:
            raise ValueError('invalid movement envelope')
        result[s]=cover(items,limit,slack)
    return result
