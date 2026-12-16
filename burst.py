"""Early empty-field inverse placement query driven by video marker samples.

Use moving=True for a finite moving-field model, otherwise end the model
before independent actor movement is needed. A hypothesis is a whole
trajectory, never a new marker shift per encounter.
"""
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import product
from operator import or_
from pathlib import Path
import argparse
import json
import math
import time

import numpy as np

from constraints import interval, members, tape, mask, spread, demands, Pairs, slide
from geometry import Geometry
from player.movement import TAU
from resources import Game, Q, eligible_groups, scaled_range
from rom.rom_assets import Assets
from tracks import world


class EntryWindowError(ValueError):
    """Finite entry window would erase an incoming parent history."""


class InsufficientObservationError(ValueError):
    """Missing video evidence cannot support a physical trajectory."""


@dataclass(frozen=True)
class Birth:
    node: int
    point: tuple
    group: int
    draw: int
    ms: int


class Opening:
    def __init__(self, game, key, seed, lo, hi, max_updates=130, assets=None):
        self.geo = Geometry(game.graph(key), assets or Assets(game.path))
        self.groups = game.groups(key)
        self.entries = interval(lo,hi)
        self.raw = tape(seed,hi+max_updates*3)
        self.max_updates = max_updates

    @lru_cache(None)
    def range_bits(self, n, i, j):
        lo,hi = scaled_range(n,i,j)
        return mask((self.raw>=lo) & (self.raw<hi))

    @lru_cache(None)
    def modulo(self, n, i):
        return mask(self.raw % n == i)

    @lru_cache(None)
    def species(self, group, species):
        g, = (g for g in self.groups if g['id']==group)
        total = sum(w for s,w in g['entries'])
        out = before = 0
        for s,w in g['entries']:
            if s==species and w:
                out |= self.range_bits(total,before,before+w)
            before += w
        return out

    def successors(self, p, yaw, tod, elapsed, wait, actors, y, support, home=None, party=()):
        """Yield dag edges; group and species draws stay on the same Z bits."""
        if wait < 1000 or len(actors)>=12 or sum(
                abs(x-p[0])<=15*Q and abs(z-p[2])<=15*Q and -Q//2<=h-p[1]<=3*Q//2
                for _,(x,h,z) in ((a.node,a.point) for a in actors))>=3:
            yield (wait,actors,y),support
            return
        f,choices = self.geo.options(p,yaw,{a.node for a in actors},home,party)
        if not choices:
            yield (wait,actors,y),support
            return
        d = y+int(f)
        for i,(node,q) in enumerate(choices):
            alive = support & (self.modulo(len(choices),i)>>d) if f else support
            if not alive:
                continue
            if q is None or any(all(abs(a-b)<=radius*Q for a,b,radius in zip(
                    q,actor.point,(3,5,3))) for actor in actors):
                yield (wait,actors,d),alive
                continue
            groups = eligible_groups(self.groups,self.geo.nodes[node]['attr'],tod)
            if not groups:
                yield (wait,actors,d),alive
            for j,g in enumerate(groups):
                chosen = alive & (self.range_bits(len(groups),j,j+1)>>(d+1))
                if not chosen:
                    continue
                if wait < 1000*g['delay']:
                    yield (wait,actors,d+1),chosen
                else:
                    a = Birth(node,q,g['id'],d+2,elapsed)
                    yield (0,actors+(a,),d+2),chosen

    def explain(self, actors, support, boxes):
        # Each physical slot is used at most once per frame. Reappearance
        # reads the original draw again; never translate it to a new B.
        if not boxes:
            return support
        if len(boxes)>len(actors):
            return 0
        (species,region),*rest = boxes
        out = 0
        for i,a in enumerate(actors):
            if region and not any(all(lo<=x/Q<=hi for x,(lo,hi) in zip(
                    a.point[::2],pair)) for pair in region):
                continue
            guard = reduce(or_,(self.species(a.group,s) for s in species),0)
            ok = support & (guard>>a.draw)
            if ok:
                out |= self.explain(actors[:i]+actors[i+1:],ok,rest)
        return out

    def solve(self, updates, tod, extra=None):
        if len(updates)>self.max_updates:
            raise ValueError('too many updates for this opening')
        frontier = {(0,(),0): self.entries}
        elapsed=0
        for index,step in enumerate(updates,1):
            dt,p,yaw,observations=step[:4]
            elapsed += dt
            dest = {}
            for (wait,actors,y),bits in frontier.items():
                for key,b in self.successors(p,yaw,tod,elapsed,wait+dt,actors,y,bits,
                                             step[6] if len(step)>6 else None,
                                             step[7] if len(step)>7 else ()):
                    # Known pickup update is after generation, before actor updates.
                    if extra:
                        key = key[0],key[1],key[2]+extra.get(str(index),0)
                        if key[2]>=len(self.raw)-self.entries.bit_length():
                            raise ValueError("draw tape too short for extra schedule")
                    for boxes in observations:
                        b = self.explain(key[1],b,boxes)
                        if not b:
                            break
                    if b:
                        dest[key] = dest.get(key,0) | b
            frontier = dest
            if not frontier:
                break
        return frontier


class Trail:
    """Measured marker centerline with a common Q12 perturbation.

    Profiles are finite approximations, not an exhaustive inverse of motion.
    """
    def __init__(self, episode, log, spec, assets=None, terrain=None):
        start = min(spec['starts'])
        end = spec['cut']
        pts = []
        self.markers=[]
        self.signals=[]
        self.rendered=[]
        self.walk=spec.get('walk')
        self.terrain=terrain
        self.rejected=0
        self.marker_clock=self.walk and self.walk.get('marker_clock')
        if self.marker_clock:
            self.marker_scale=assets.configs[episode['map']]['scale']
        self.crossings=[]
        self.clock_tested=0
        self.clock_compatible=0
        self.clock_best_failures=None
        last_cell=None
        if self.walk:
            from walking import initialize
            self.motion,self.origin=initialize(assets,episode['map'],self.walk)
        for row in log:
            m = row['map']
            if spec.get('render_clock') and start-.051<=row['t']<=end+.07:
                self.rendered.extend(q for q in row.get('render',()) if start-.05<=q['t']<=end)
            if start<=row['t']<=end and m and m['key']==episode['map'] and row.get('arrow'):
                self.signals.append((row['t'],row['arrow']['direction']))
            if start<=row['t']<=end and m and m['key']==episode['map'] and m['xz']:
                if not self.walk or len(m["xz"]) <= self.walk.get("marker_cap",1):
                    self.markers.append((row["t"],m["xz"]))
                if len(m['xz'])==1:
                    pts.append((row['t'],*(sum(r)//2 for r in m['xz'][0])))
                    if self.marker_clock and m.get('cell'):
                        a,b=m.get('last_pixel_change') or (None,None)
                        if (last_cell and a is not None and abs(a-last_cell[0])<1e-4 and
                                abs(b-row['t'])<1e-4 and 0<b-a<=self.marker_clock.get('max_gap',.15)):
                            self.crossings.append((a,b,last_cell[1],m['cell']))
                        last_cell=(row['t'],m['cell'])
        if len(pts)<2:
            raise InsufficientObservationError('too few unambiguous marker samples')
        self.t,self.x,self.z = np.asarray(pts).T
        self.spec = spec
        self.observed = [s for s in episode['samples'] if start<=s['t']<=end]
        if not self.observed:
            raise InsufficientObservationError('no positive observations through cutoff')
        self.relative={}
        for sample in self.observed:
            offsets=[]
            for k,species in enumerate(sample['boxes']):
                calibration=spec['camera']
                if spec.get('score_slack') and 'confidence' in sample:
                    residual=spec['score_slack']*max(0.,.90-sample['confidence'][k])
                    calibration=dict(calibration,error=calibration['error']+residual)
                region=(world(sample['xywh'][k],[[[0,0],[0,0]]],calibration)
                        if spec.get('enemy_geometry',True) else None)
                offsets.append((species,region))
            self.relative[id(sample)]=offsets


    def paths(self):
        s = self.spec
        render=s.get('render_clock')
        if render:
            from vision.clock import from_records,make_updates
            if not self.rendered:
                raise ValueError('render clock requires a --clock observation stream')
            events=list(from_records(self.rendered,render.get('magnitude',.7),render.get('coverage',.11)))
            chronology=(('render',phase) for phase in render.get('lead',[0,1]))
            clocks=list(chronology)
        else:
            clocks=s['cycles']
        for start,cycle in product(s['starts'],clocks):
            combinations=len(s['dx'])*len(s['dz'])*len(s['angles'])*len(s['heights'])*len(s['tod'])
            if start>self.observed[0]['t']:
                self.rejected+=combinations
                continue
            times, dt,tick = [],[],None
            if render:
                update=make_updates(events,start,s['cut'],lead=cycle[-1])
                for t,ms,k in update:
                    times.append(t);dt.append(ms)
                tick=[k for _,_,k in update]
            else:
                if not cycle or min(cycle)<1:raise ValueError('invalid clock')
                elapsed=0
                while elapsed+cycle[len(dt)%len(cycle)] <= round((s['cut']-start)*1000):
                    dt.append(cycle[len(dt)%len(cycle)])
                    elapsed+=dt[-1]
                    times.append(start+elapsed/1000)
            grid = np.array(times)
            self.current_times=grid
            if not times or self.observed[0]['t']<times[0]-1e-6:
                self.rejected+=combinations
                continue
            # Speed-smoothed heading uses only marker observations up to cut.
            def interp(t):
                return np.interp(t,self.t,self.x),np.interp(t,self.t,self.z)
            x,z=interp(grid)
            x0,z0=interp(grid-.25)
            x1,z1=interp(grid+.25)
            yaw=np.rint(np.arctan2(x1-x0,z1-z0)*TAU/math.tau).astype(int)
            ix=[[] for _ in times]
            for sample in self.observed:
                j=np.searchsorted(grid,sample['t']+1e-6,side='right')-1
                if j<0:
                    raise ValueError('observation before first update')
                ix[j].append(sample)
            if self.walk:
                from walking import steering,propose,mismatch,arrow_track
                lead=self.walk['lead_ms']/1000
                if lead<=0 or self.walk.get('slack',0)<0:
                    raise ValueError('invalid physical trajectory parameters')
                aims=steering(self.t,self.x,self.z,grid,lead)
            for dx,dz,angle,h in product(s['dx'],s['dz'],s['angles'],s['heights']):
                if self.walk:
                    if self.walk.get('arrow'):
                        path=arrow_track(self.motion,self.origin,times,aims,self.signals,tick or s.get('ticks',2),
                                         self.walk['wait'],dx,dz,angle,self.walk.get('yaw'),
                                         self.walk.get('max_gap',.18),self.walk.get('xscale',1.),
                                         self.walk.get('arrow_offset',0.),self.walk.get('arrow_weight',.5),
                                         self.walk.get('instant_target',False))
                    else:
                        path=propose(self.motion,self.origin,aims,tick or s.get('ticks',2),self.walk['wait'],
                                     dx,dz,angle,self.walk.get('yaw'),self.walk.get('instant_target',False))
                    error=mismatch(path,times,self.markers,self.origin,start)
                    if error>self.walk.get('slack',0):
                        self.rejected+=len(s['tod'])
                        continue
                    if self.marker_clock and self.crossings:
                        from walking import marker_clock_score
                        scale=self.marker_scale
                        _,failures=marker_clock_score(path,times,self.origin,self.crossings,scale,
                               self.marker_clock.get('bias_limit',3),self.marker_clock.get('jitter_s',.067),
                               self.marker_clock.get('pixel_slack',2))
                        self.clock_tested+=len(s['tod'])
                        self.clock_compatible+=len(s['tod'])*(failures==0)
                        if self.clock_best_failures is None or failures<self.clock_best_failures:
                            self.clock_best_failures=failures
                updates=[]
                altitude=self.origin['raw'][1] if self.walk and self.terrain else h
                for i,step in enumerate(dt):
                    if self.walk:
                        p=(path[i].x,h,path[i].z)
                        heading=path[i].yaw
                    else:
                        p=(round(x[i])+dx,h,round(z[i])+dz)
                        heading=int(yaw[i])+angle
                    if self.terrain:
                        y=self.terrain.ground((p[0],altitude,p[2]))
                        if y is None:
                            updates=[]
                            break
                        altitude=y
                        p=(p[0],y,p[2])
                    views=[]
                    if ix[i]:
                        px,pz=p[0]/4096,p[2]/4096
                        for sample in ix[i]:
                            boxes=[]
                            for species,region in self.relative[id(sample)]:
                                positions=None if region is None else [
                                    [(x0+px,x1+px),(z0+pz,z1+pz)] for (x0,x1),(z0,z1) in region]
                                boxes.append((species,positions))
                            views.append(boxes)
                    updates.append((step,p,heading,views,tick[i]) if tick else (step,p,heading,views))
                if not updates:
                    self.rejected+=len(s['tod'])
                    continue
                for tod in s['tod']:
                    yield (start,cycle,dx,dz,angle,h,tod),updates


def remaining(opening, births, profile, bits):
    """For each required old-or-new assignment retain the SAME earlier Z.

    A birth need not have been visible at cut. A later glimpse of the same
    individual consumes nothing. Moving away and returning is allowed here.
    """
    if not profile:
        yield (),bits
        return
    sp,*rest = profile
    for other,allowed in remaining(opening,births,rest,bits):
        yield (sp,)+other,allowed
    for i,(_,group,draw) in enumerate(births):
        ok = bits & (opening.species(group,sp)>>draw)
        if ok:
            yield from remaining(opening,births[:i]+births[i+1:],rest,ok)


def extend(opening, pairs, frontier, frames, limits):
    output = 0
    for profile in demands(frames,minimal=False):
        cache = {}
        for (y,births),entry in frontier.items():
            for need,z in remaining(opening,births,profile,entry):
                cache[need] = cache.get(need,0) | (z<<y)
        for need,at in cache.items():
            if not need:
                output |= spread(at,*limits['no_new'])
                continue
            end = slide(pairs,[[[sp] for sp in need]],at,limits['before'],
                        limits['between'],limits['after'])
            output |= reduce(or_,end.values(),0)
    return output


def signature(profile, shared):
    start,cycle,dx,dz,angle,h,tod=profile
    params=dict(cycle=tuple(cycle),dx=dx,dz=dz,angle=angle,height=h,tod=tod)
    return tuple(params[k] for k in shared)


def analyze(game, obs, log, spec, seed, entries=None, assets=None, shared=(), carry=None, pickup=None):
    e=obs['episodes'][spec['episode']]
    if spec['cut']>obs['last'] or min(spec['starts'])<obs.get('start',0):
        raise ValueError('cut outside captured segment')
    if e.get('errors'):
        raise ValueError('burst needs reviewed detections, not a drop budget')
    moving=spec.get("moving",False)
    if assets is None:
        assets=Assets(game.path)
    a=Opening(game,e['map'],seed,*spec['entry'],max_updates=800 if moving else 130,assets=assets)
    if moving:
        backend=spec.get('backend','python')
        if backend=='native':
            from native_field import NativeField as Field
        elif backend=='python':
            from rolling import Field
        else:
            raise ValueError('unknown moving-field backend')
        model=Field(a,assets,game,e['map'],spec)
    else:
        model=a
    window=a.entries
    if entries is not None and isinstance(entries,int):
        if shared:
            raise ValueError('shared keys required for entry sets')
        entries={():entries}
    if entries and any(v & ~window for v in entries.values()):
        raise EntryWindowError('next entry range would truncate support')
    schedule=spec.get('extra',{})
    if any(not (str(i).isdigit() and 1<=int(i)<=a.max_updates and type(v) is int and v>=0)
           for i,v in schedule.items()):
        raise ValueError('bad post-generation draw schedule')
    if any(str(int(k))!=k for k in schedule):
        raise ValueError('extra keys must be decimal strings')
    if pickup:
        from pickup import effective
        if spec['cut']!=spec['end'] or spec['later'].get('no_new')!=[0,0]:
            raise ValueError('pickup clock needs explicit calls through field end')
        if entries is not None and 'gap_calls' not in spec:
            raise ValueError('list inter-field effective-ms calls explicitly, even []')
        window &= ~((1<<pickup.minimum)-1)
    terrain=None
    if spec.get('terrain'):
        from rom.terrain import load_terrain
        terrain=load_terrain(game.path,e['map'])
    trail=Trail(e,log,spec,assets,terrain)
    summary={}
    split={}
    n=ok=runs=0
    traces=[]
    paths=[]
    prior_pose={}
    phases={}
    if entries is not None:
        for key,bits in entries.items():
            if pickup:
                label,phase=key
                phase,cross=pickup.advance(phase,tuple(spec['gap_calls']))
                bits <<= 2*len(cross)
            else:
                label,phase=key,None
            if bits & ~window:
                raise EntryWindowError('next field window excludes an incoming history')
            group=phases.setdefault(label,{})
            group[phase]=group.get(phase,0)|bits
    for profile,updates in trail.paths():
        updates=a.geo.path_updates(updates,spec)
        if spec.get('party_lags_ms'):
            from bisect import bisect_right
            # Delayed route proxies are a sensitivity profile, not measured
            # follower positions or a full party motion emulator.
            track=trail.current_times
            def follower(t,m):
                j=bisect_right(track,t-m*.001)-1
                return updates[max(0,j)][1]
            if any(len(u)<7 for u in updates):
                raise ValueError('party_lags_ms requires a protagonist node profile')
            updates=[(*u,tuple(follower(t,m) for m in spec['party_lags_ms']))
                     for u,t in zip(updates,track)]
        n+=1
        index=n-1
        poses=[]
        for stamp in spec.get('pose_trace',()):
            j=np.searchsorted(trail.current_times,stamp+1e-7,side='right')-1
            if j>=0:
                _,point,yaw,_=updates[j][:4]
                poses.append((stamp,point,yaw))
                prior_pose.setdefault(stamp,[]).append(point)
        calibration=signature(profile,shared)
        if entries is None:
            incoming={pickup.start if pickup else None:window}
        else:
            incoming=phases.get(calibration,{})
        if any(int(k)>len(updates) for k in schedule):
            raise ValueError('extra event after cutoff for some clock')
        survived=False
        batch={}
        for phase,bits in incoming.items():
            if not bits:
                continue
            if pickup:
                leave,draws=pickup.advance(phase,effective(updates,spec))
                label=(calibration,leave)
            else:
                label,draws=calibration,()
            # Equal consumption schedules can share physics even when the
            # residual scan phase differs. Split again before the next map.
            batch.setdefault(draws,[]).append((label,bits,phase))
        for draws,parents in batch.items():
            a.entries=reduce(or_,(bits for _,bits,_ in parents),0)
            local=schedule.copy()
            for index,_ in draws:
                local[str(index)]=local.get(str(index),0)+2
            runs+=1
            result=model.solve(updates,profile[-1],local)
            survived |= bool(result)
            for (_,actors,y),bits in result.items():
                live=tuple(m.birth for m in actors) if moving else actors
                key=(y,tuple((a.geo.nodes[m.node]['id'],m.group,m.draw) for m in live))
                summary[key]=summary.get(key,0)|bits
                for label,original,phase in parents:
                    valid=bits & original
                    if not valid:
                        continue
                    bucket=split.setdefault(label,{})
                    bucket[key]=bucket.get(key,0)|valid
                    if spec.get('trace'):
                        t=dict(profile=profile,Y=y,births=key[1],ms=[m.ms for m in live],
                               at_start=phase,scan_draws=draws,partition=label,path_index=index)
                        if spec.get('trace_raw'):
                            t['Z_raw']=valid
                        else:
                            t['Z_hex']=hex(valid)
                        traces.append(t)
        if survived and poses:
            paths.append(dict(path_index=index,profile=profile,poses=poses))
        ok+=survived
    out=dict(map=e['map'],cut=spec['cut'],samples=len(trail.observed),
             hypotheses=n+trail.rejected,marker_rejected=trail.rejected,
             supported=ok,classes=len(summary),solves=runs)
    if trail.marker_clock:
        out['marker_clock_diagnostic']=dict(crossings=len(trail.crossings),tested=trail.clock_tested,
                           compatible=trail.clock_compatible,best_failures=trail.clock_best_failures)
    if pickup:
        out['pickup']=dict(spring=pickup.spring,first_end=pickup.end,
                           sites_due=len(pickup.free),past_minimum=pickup.minimum)
    entries=reduce(or_,summary.values(),0)
    at=reduce(or_,(bits<<y for (y,_),bits in summary.items()),0)
    out.update(Z_count=entries.bit_count(),A_count=at.bit_count(),
               Z=list(members(entries)),A=list(members(at)),
               branches=[dict(Y=y,births=b,n=v.bit_count()) for (y,b),v in summary.items()])
    if moving:
        out.update(work=model.work,peak=model.peak)
    if 'later' in spec:
        end = spec['end']
        if end < spec['cut'] or end>obs['last']:
            raise ValueError('invalid observation end')
        frames = [row['boxes'] for row in e['samples'] if spec['cut']<row['t']<=end]
        by_key={}
        pairs=Pairs(game,e['map'],a.raw)
        for label,bucket in split.items():
            tail=extend(a,pairs,bucket,frames,spec['later'])
            if tail:
                by_key[label]=tail
        if carry is not None:
            carry.update(by_key)
        if pickup or shared:
            out['partitions']=[dict(key=k,n=v.bit_count()) for k,v in by_key.items()]
        r=reduce(or_,by_key.values(),0)
        out.update(end=end,end_count=r.bit_count(),end_A=list(members(r)))
    if traces:
        out['trace']=traces
    if paths:
        out['pose_paths']=paths
    if prior_pose:
        out['pose_prior']=[dict(t=t,xyz=[[min(x),max(x)] for x in zip(*samples)])
                           for t,samples in sorted(prior_pose.items())]
    return out


def make_sweep(game,spec,seed):
    if 'pickup' in spec:
        from pickup import Sweep
        return Sweep(game.path,seed,spec['pickup'],spec['fields'][0]['entry'][1])


def decide(game,seed,spec,entry,assets,prepared=None):
    from shrine_search import Shrine
    parents=reduce(or_,entry.values(),0)
    gap=spec['to_shrine']
    model=Shrine(game,seed,spread(parents,*gap),spec.get('horizon',110),assets,
                 terrain=spec.get('shrine_terrain',False),drive=spec.get('shrine_drive'))
    if prepared is not None:model.prepared=prepared
    from controls import evaluate_mode
    return evaluate_mode(model,parents,gap,spec)


def warm_shrine(game,seed,spec,assets):
    # The ROM and action scripts determine these geometric gates. No AT
    # candidate or enemy observation enters this cache.
    from shrine_search import Shrine,scripts
    from controls import pulses
    m=Shrine(game,seed,1,spec.get('horizon',110),assets,
             terrain=spec.get('shrine_terrain',False),drive=spec.get('shrine_drive'))
    if 'all_33_34' in spec:
        keys=[((2,),d) for d in set(spec['all_33_34'])]
    else:
        keys=set()
        for p in spec['profiles']:
            ticks=p.get('ticks',2)
            keys.add(((ticks,) if isinstance(ticks,int) else tuple(ticks),p.get('input_delay',0)))
        keys=list(keys)
    trial=tuple(pulses() if spec.get('policy') else scripts())
    if len(trial)*len(keys)*m.horizon>4_000_000:
        return {}
    return {(s,t,d):m.motion_trace(s,t,d) for s in trial for t,d in keys}


def connect(game, obs, log, spec, seed):
    if 'fields' not in spec:
        return analyze(game,obs,log,spec,seed)
    assets = Assets(game.path)
    pickup=make_sweep(game,spec,seed)
    entry = None
    fields = []
    shared=spec.get('shared',[])
    last = -1
    for field in spec['fields']:
        if field['episode'] <= last:
            raise ValueError('field order or duplicated episode')
        last = field['episode']
        if entry is not None:
            entry = {k:spread(v,*field['gap']) for k,v in entry.items()}
        after={}
        result=analyze(game,obs,log,field,seed,entry,assets,shared,after,pickup)
        fields.append(result)
        if 'end_A' not in result:
            raise ValueError('give a later block even for known zero-consumption tail')
        entry=after
        if not entry:
            return dict(fields=fields,status='no support under these hypotheses')
    if not fields:
        raise ValueError('empty field list')
    response = dict(fields=fields,shared=shared,seed=seed)
    if spec.get('legacy_spawn_study') is True and 'to_shrine' in spec:
        response['spawn']=decide(game,seed,spec,entry,assets)
    return response


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('rom','obs','log','config'):
        p.add_argument(arg,type=Path)
    p.add_argument('--seed',required=True,type=lambda x:int(x,0))
    args=p.parse_args()
    start=time.perf_counter()
    result=connect(Game(args.rom),json.loads(args.obs.read_text(encoding='utf8')),
                   [json.loads(x) for x in args.log.read_text(encoding='utf8').splitlines()],
                   json.loads(args.config.read_text(encoding='utf8')),args.seed)
    result['wall_s']=time.perf_counter()-start
    print(json.dumps(result))
