"""Run native v7 against a real-time observation stream, without OpenCV or MKV.

Protocol: one record per observed PTS on stdin; see vision.stream. It is valid
to deliver a detection-free frame. Missing evidence is not negative evidence.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

from burst import analyze, make_sweep, EntryWindowError, InsufficientObservationError
from rolling import UnsupportedFieldModel
from controls import reverse
from constraints import members, spread
from resources import Game
from rom.rom_assets import Assets


def join(key):
    if isinstance(key,(tuple,list)):
        return tuple(map(join,key))
    return key


def reverse_fields(results,fields,pickup):
    """Intersect supported branches backwards, not independently by minima.

    Each trace is one start pose, one physical history at the cut and its
    exact surviving entry bitset. Between fields retain the same calibration
    and sweep phase, including the phase change during known boundary calls.
    """
    need=None
    for i in range(len(results)-1,-1,-1):
        r=results[i]
        if fields[i]['end']!=fields[i]['cut'] or fields[i]['later']['no_new']!=[0,0]:
            raise ValueError('reverse_fields needs explicit tracking to every endpoint')
        keep={}
        z_union=a_union=0
        paths=set()
        for row in r.get('trace',[]):
            key=join(row['partition'])
            y=row['Y']
            bits=row['Z_raw'] if 'Z_raw' in row else int(row['Z_hex'],16)
            if need is not None:
                d=0
                if pickup:
                    cal,phase=key
                    phase,events=pickup.advance(phase,tuple(fields[i+1]['gap_calls']))
                    key=cal,phase
                    d=2*len(events)
                z_next=need.get(key,0)
                if not z_next:continue
                bits &= reverse(z_next,*fields[i+1]['gap'])>>(d+y)
            if not bits:continue
            paths.add(row.get('path_index'))
            parent_key=(join(row['partition'][0]),join(row['at_start'])) if pickup else key
            keep[parent_key]=keep.get(parent_key,0)|bits
            z_union|=bits;a_union|=bits<<y
        joined=[p for p in r.get('pose_paths',[]) if p['path_index'] in paths]
        summary={}
        for p in joined:
            for t,point,yaw in p['poses']:
                record=summary.setdefault(t,[[],[],[],set()])
                for dims,value in zip(record[:3],point):dims.append(value)
                record[3].add(yaw)
        domains=[dict(t=t,xyz=[[min(v),max(v)] for v in r0[:3]],yaw=sorted(r0[3]))
                 for t,r0 in sorted(summary.items())]
        r['backward']=dict(entry=list(members(z_union)),at=list(members(a_union)),
                           surviving_paths=len(paths),poses=domains)
        need=keep
    return results


def observations(segment,spec,strict):
    rows=segment['rows']
    key=segment['key']
    cut=spec['cut']
    samples=[]
    eligible=[]
    tracks={}
    provisional=0
    for row in rows:
        if row['t']>cut:break
        h=[x for x in row['hits'] if x.get('seen',0)>=strict]
        if not spec.get('allow_provisional',False):
            clean=[x for x in h if x.get('appearance_path')!='pigment_only']
            provisional+=len(h)-len(clean)
            h=clean
        h=[x for x in h if x['score']>=spec.get('score_min',0.) and
           (not spec.get('only_strong') or x.get('confidence')=='strong')]
        eligible.append((row,h))
        for hit in h:
            k=hit['track']
            if k not in tracks or tracks[k][0]<hit['score']:
                tracks[k]=hit['score'],row['t']
    for row,h in eligible:
        if spec.get('peaks_only'):
            h=[x for x in h if tracks[x['track']][1]==row['t']]
        if h:
            sample=dict(t=row['t'],boxes=[x.get('options',[x['species']]) for x in h],
                        xywh=[x['xywh'] for x in h],xz=row['map']['xz'],
                        confidence=[x['score'] for x in h])
            samples.append(sample)
    e=dict(map=key,samples=samples)
    return dict(kind='stream_proposals',start=spec['min_start'],last=cut,episodes=[e],
                provisional_omitted=provisional)


def fit(spec,segment,next_first):
    params=deepcopy(spec)
    onset=segment['first']
    end=segment['last']
    observed_entry=[segment['before'],onset]
    # Retain a measured/declared margin instead of taking first known image
    # as an exact warp clock. Origin wait and fade start remain distinct.
    offsets=params.pop('entry_offsets')
    starts=[round(onset+x,6) for x in offsets]
    params.update(starts=starts,min_start=min(starts+[onset]))
    params['episode']=0
    params['cut']=params['end']=end
    if min(params['starts'])>=end:raise ValueError('segment too short')
    params['later']={'no_new':[0,0]}
    params['trace']=True
    params['trace_raw']=True
    params['pose_trace']=[round(onset+(end-onset)*i/8,6) for i in range(1,9)]
    params['backend']='native'
    if params.get('walk') and params['walk'].get('source')=='previous':
        if not segment['previous']:
            raise ValueError('no observed predecessor for the warp')
        params['walk']['source']=segment['previous']
    return params,observed_entry,[end,next_first]



def at_summary(last,model,gap=None):
    """Current AT on the *video endpoint*, not a robust action over parents."""
    possible=sorted(set(last.get('backward',{}).get('at',[])))
    result=dict(map=last['map'],at_s=model['end'],assurance='finite_conditional',
                count=len(possible),candidates=possible,identified_at=None)
    if not possible:
        result['state']='model_inconsistent'
        return result
    result.update(possible_interval=[possible[0],possible[-1]],
                  state='identified_in_model' if len(possible)==1 else 'ambiguous_in_model')
    if len(possible)==1:
        result['identified_at']=possible[0]
    if gap is not None:
        lo,hi=gap
        if not 0<=lo<=hi:raise ValueError('invalid shrine entry gap')
        result['shrine_entry_interval']=[possible[0]+lo,possible[-1]+hi]
        result['identified_shrine_entry']=(possible[0]+lo if len(possible)==1 and lo==hi else None)
    return result

class Stream:
    def __init__(self,game,assets,config,seed,pool):
        self.game,self.assets,self.config,self.seed=game,assets,config,seed
        self.pool=pool
        self.model=config['fields']
        self.history=[]
        self.active=None
        self.pending=[]
        self.prior_t=None
        self.origin=None
        self.future=None
        self.gap_failure=None
        self.pickup=make_sweep(game,config,seed)
        self.start=time.perf_counter()
        self.max_age=config.get('blank_seconds',.3)
        self.max_gap=config.get('max_transition_seconds')
        self.n_min=config.get('confirm',3)
        self.strict=config.get('track_samples',3)

    def extend(self,before,segment,field,observed_entry,observed_exit):
        entry=None
        results=[]
        if before:
            results,entry=before.result()
            if not entry:return results,{}
            entry={k:spread(v,*field['gap']) for k,v in entry.items()}
        support={}
        observe=observations(segment,field,self.strict)
        if not observe['episodes'][0]['samples']:
            r=dict(map=segment['key'],status='no accepted enemy observations')
        else:
            try:
                r=analyze(self.game,observe,segment['rows'],field,self.seed,entry,self.assets,
                          self.config.get('shared',[]),support,self.pickup)
            except EntryWindowError as error:
                r=dict(map=segment['key'],status='entry window insufficient',detail=str(error))
            except InsufficientObservationError as error:
                r=dict(map=segment['key'],status='insufficient player observations',detail=str(error))
            except UnsupportedFieldModel as error:
                r=dict(map=segment['key'],status='unsupported field model',detail=str(error))
        r.update(entry_window_s=observed_entry,exit_window_s=observed_exit,
                 provisional_omitted=observe['provisional_omitted'],
                 ready_after_s=time.perf_counter()-self.start)
        print(json.dumps({'event':'field','map':r['map'],'support':r.get('A_count'),
                          'exit_window_s':observed_exit,
                          'ready_after_s':r['ready_after_s']}),flush=True)
        return results+[r],support

    def close(self,t):
        a=self.active
        self.active=None
        if not a:return
        previous_index=len(self.history)
        if previous_index>=len(self.model):return
        field=self.model[previous_index]
        if a['key']!=field['map']:
            if previous_index>0:
                self.gap_failure=dict(expected=field['map'],seen=a['key'],first=a['first'])
            return
        if previous_index>0 and self.max_gap is not None:
            distance=a['first']-self.history[-1]['cut']
            if distance>self.max_gap:
                self.gap_failure=dict(expected=field['map'],unobserved_s=distance)
                return
        settings,enter,exit=fit(field,a,t)
        self.history.append(settings)
        self.future=self.pool.submit(self.extend,self.future,a,settings,enter,exit)

    def add(self,row):
        t=row['t']
        if self.prior_t is not None and t<=self.prior_t:
            raise ValueError('PTS must increase')
        key=row['map'] and row['map']['key']
        if (row.get('scene') or {}).get('kind')=='battle':
            # Definite battle; do not stitch a same-name return as if this
            # were an unbroken field history with the same monster slots.
            self.pending=[]
            self.close(t)
            self.prior_t=t
            return bool(self.gap_failure) or len(self.history)>=len(self.model)
        # Short fades/missing title samples are not evidence of fresh entry.
        # Emit a closed segment when a map transition is confirmed, or after
        # sufficient absence with a caller-specified first contact policy.
        if self.active and key==self.active['key']:
            self.active['rows'].append(row)
            self.active['last']=t
            self.pending=[]
        elif key:
            m=self.pending
            if m and m[-1]['map']['key']!=key:m=[]
            if not m:self.before=self.prior_t
            m.append(row);self.pending=m
            if len(m)>=self.n_min:
                prev=self.active['key'] if self.active else self.origin
                self.close(m[0]['t'])
                self.active=dict(key=key,first=m[0]['t'],before=self.before,
                                 last=t,previous=prev,rows=m)
                self.origin=key
                self.pending=[]
        else:
            self.pending=[]
            if self.active and self.config.get('close_on_missing') and t-self.active['last']>=self.max_age:
                self.close(t)
        self.prior_t=t
        return bool(self.gap_failure) or len(self.history)>=len(self.model)

    def result(self):
        self.close(None)
        if not self.future:
            return dict(event='decision',purpose='identify_at',status='missing configured fields')
        fields,entry=self.future.result()
        report=dict(event='decision',purpose='identify_at',fields=fields,seed=self.seed,source='stream_proposals')
        if self.gap_failure:
            report['status']='unverified connection between modeled maps'
            report['gap']=self.gap_failure
        elif fields and not entry:
            report['status']=fields[-1].get('status','no support in conditional model')
            report['blocked_at']=fields[-1]['map']
        elif len(self.history)!=len(self.model) or len(fields)!=len(self.model):
            report['status']='missing covered field'
        else:
            reverse_fields(fields,self.history,self.pickup)
            report['at_result']=at_summary(fields[-1],self.history[-1],self.config.get('to_shrine'))
        if not self.config.get('trace'):
            for r in fields:
                r.pop('trace',None)
                r.pop('pose_paths',None)
        else:
            for r in fields:
                for node in r.get('trace',()):
                    if 'Z_raw' in node:node['Z_hex']=hex(node.pop('Z_raw'))
        report['decision_after_s']=time.perf_counter()-self.start
        return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rom',type=Path)
    cli.add_argument('config',type=Path)
    cli.add_argument('--seed',type=lambda x:int(x,0),required=True)
    args=cli.parse_args()
    config=json.loads(args.config.read_text(encoding='utf8'))
    g=Game(args.rom)
    a=Assets(g.path)
    for field in config['fields']:
        key=field['map']
        g.graph(key)
        g.groups(key)
        if field.get('actor_ground') or field.get('terrain'):
            from rom.terrain import load_terrain
            load_terrain(g.path,key)
    if any(f.get('moving') for f in config['fields']):
        from rolling import behaviours
        behaviours(g.path)
        from native_field import loader
        loader()
    with ThreadPoolExecutor(max_workers=1) as pool:
        stream=Stream(g,a,config,args.seed,pool)
        for line in sys.stdin:
            try:
                if stream.add(json.loads(line)):break
            except BrokenPipeError:
                return
        r=stream.result()
    print(json.dumps(r,separators=(',',':')),flush=True)


if __name__=='__main__':
    main()
