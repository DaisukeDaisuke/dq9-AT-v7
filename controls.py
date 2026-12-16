"""Choose an input by the *entire* possible post-field consumption interval.

No one game input is recommended unless it works for all the current parents.
The secondary table is only for a subsequent observation that narrows them.
"""
from functools import reduce
from operator import or_
from pathlib import Path
import argparse
import json
import time

from constraints import spread, members
from resources import Game
from shrine_search import Shrine, scripts


def all_offsets(bits, low, high):
    """Parent p survives iff every p+d is in bits. O(log width) shifts."""
    if not 0<=low<=high:
        raise ValueError('invalid gap')
    size=high-low+1
    block=bits>>low
    result=None
    used=0
    length=1
    while size:
        if size&1:
            result=block>>used if result is None else result & (block>>used)
            used+=length
        size>>=1
        block &= block >> length
        length*=2
    return result


def pulses():
    yield from scripts()
    for wait in (0,3,7,12):
        for up in range(6,42,2):
            for pause in (1,3,6,9,12):
                for more in range(2,31,4):
                    for down in (0,1,5):
                        yield wait,up,0,pause,more,down


def gate_profiles(horizon,delays=(0,1),choices=(33,34),begin=1000,birth=3000):
    """Exact reduction for a fixed tick count and no other clock consumers.

    Until birth only the first crossing of each clock threshold matters.
    Among paths with a common pair of crossings retain the one maximizing
    elapsed time on the second crossing. Then use only the largest step:
    this maximizes every possible later birth time in the same class.
    """
    if (horizon<1 or not delays or min(delays)<0 or not choices or min(choices)<1
            or not 0<begin<birth):
        raise ValueError('invalid clock bounds')
    active={(0,None):()}
    done={}
    for i in range(1,horizon+1):
        nxt={}
        for (t,first),prefix in active.items():
            for step in choices:
                after=t+step
                a=first if first is not None else (i if after>=begin else None)
                if after>=birth:
                    if (a,i) not in done or done[a,i][0]<after:
                        done[a,i]=after,prefix+(step,)+(max(choices),)*(horizon-i)
                else:
                    nxt[after,a]=prefix+(step,)
        active=nxt
        if not active:
            break
    # Any path that stays under the second gate proves no input can
    # guarantee a first birth by this horizon. Keep one such witness.
    if active:
        done[None,None]=0,next(iter(active.values()))
    return [dict(ms=ms,input_delay=d) for _,ms in done.values() for d in delays]


def evaluate_mode(model,parents,gap,spec):
    delays=spec.get('all_33_34')
    if delays is not None:
        if 'profiles' in spec:
            raise ValueError('use all_33_34 or profiles, not both')
        profiles=gate_profiles(model.horizon,delays,birth=model.delay)
    else:
        profiles=spec['profiles']
    result=(select(model,parents,gap,profiles,pulses()) if spec.get('policy')
            else model.search(profiles))
    if delays is not None:
        result['all_33_34']=delays
    return result


def witness(model,command,entries,profiles):
    # Independent event-by-event check on the selected subset. Correlated
    # fallbacks can synchronize several different entries on the same B.
    by_entry={v:set() for v in members(entries)}
    for i,profile in enumerate(profiles):
        ok,_,events=model.evaluate(command,trace=True,**profile)
        if entries & ~ok:
            raise AssertionError('optimized result disagrees with explicit events')
        for e in events:
            if e['entry'] in by_entry:
                by_entry[e['entry']].add((e['B'],e['raw'],e['update'],e['clock']))
    return [dict(entry=a,draws=sorted(set((b,raw) for b,raw,u,t in outcomes)),
                 first_update=sorted({u for b,raw,u,t in outcomes}),
                 worst_ms=max(t for b,raw,u,t in outcomes))
            for a,outcomes in by_entry.items()]


def select(model, parents, gap, profiles, actions):
    if not profiles or not parents:
        raise ValueError('need both timing profiles and parent hypotheses')
    entries=spread(parents,*gap)
    if entries!=model.entries:
        raise ValueError('incomplete starting states')
    # Best support, then best worst-case time. Also save every candidate's
    # fastest provable result: do not optimize a majority for the singleton.
    by_time={}
    best=None
    count=0
    single=0
    for cmd in actions:
        count+=1
        times={}
        hit=entries
        for p in profiles:
            success,_,_=model.evaluate(cmd,timing=times,**p)
            hit &= success
            if not hit:
                break
        single |= hit
        guaranteed=parents & all_offsets(hit,*gap)
        if not guaranteed:
            continue
        # Drop from the successful parents those requiring a later win.
        left=guaranteed
        for t in sorted(times,reverse=True):
            if not left:
                break
            finish=left & (times[t]>>gap[0] if gap[0]==gap[1] else reverse(times[t],*gap))
            if not finish:
                continue
            score=(-left.bit_count(),t,sum(cmd),cmd)
            if best is None or score<best[0]:
                best=score,left
            key=t,sum(cmd),cmd
            by_time[key]=by_time.get(key,0)|finish
            left ^= finish
        assert not left
    groups=[]
    covered=0
    for (t,_,cmd),bits in sorted(by_time.items()):
        new=bits & ~covered
        if new:
            groups.append(dict(command=cmd,clock_ms=t,parents=list(members(new))))
            covered|=new
    report=dict(profiles=profiles,post_gap=gap,scripts=count,entries=entries.bit_count(),
                covered_entries=single.bit_count(),parents=parents.bit_count(),
                covered_parents=covered.bit_count(),conditional_groups=groups,
                unresolved=list(members(parents^covered)),common=False)
    if best:
        score,success=best
        report.update(common=success==parents,best_support=success.bit_count(),
                      best_subset=list(members(success)),subset_input=score[-1],
                      subset_clock_ms=score[1])
        reachable=spread(success,*gap)
        if isinstance(model,Shrine) and reachable.bit_count()<=128:
            report['subset_witness']=witness(model,score[-1],reachable,profiles)
        if success==parents:
            report['recommended']=score[-1]
    return report


def reverse(bits,lo,hi):
    # Union of right shifts by lo..hi, clipped below zero.
    return spread(bits,0,hi-lo)>>hi


def read_inference(path):
    body=path.read_text(encoding='utf8')
    try:
        result=json.loads(body)
    except json.JSONDecodeError:
        records=map(json.loads,(line for line in body.splitlines() if line.strip()))
        result=next((r for r in records if r.get('event')=='decision'),None)
    if not isinstance(result,dict):
        raise ValueError('no completed inference in input')
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rom',type=Path)
    cli.add_argument('inference',type=Path)
    cli.add_argument('--seed',required=True,type=lambda x:int(x,0))
    cli.add_argument('--gap',type=int,nargs=2,required=True)
    clocks=cli.add_mutually_exclusive_group(required=True)
    clocks.add_argument('--profiles',type=json.loads)
    clocks.add_argument('--all-33-34',type=int,nargs='+',metavar='INPUT_DELAY')
    cli.add_argument('--horizon',type=int,default=110)
    cli.add_argument('--short',action='store_true')
    cli.add_argument('--terrain',action='store_true')
    cli.add_argument('--shrine-drive',type=json.loads)
    cli.add_argument('--initial-clock',type=int,default=0)
    cli.add_argument('--alternate',type=Path,action='append',default=[])
    args=cli.parse_args()
    start=time.perf_counter()
    tail=set()
    marker=None
    for file in [args.inference]+args.alternate:
        o=read_inference(file)
        if 'status' in o or o.get('seed',args.seed)!=args.seed:
            raise ValueError('inconsistent observation history or seed')
        if 'fields' in o:
            final=o['fields'][-1]
            label=final['map'],final['end']
            if marker is not None and marker!=label:
                raise ValueError('cannot combine different observation endpoints')
            marker=label
            tail.update(final['end_A'])
        elif args.alternate:
            raise ValueError('alternate needs burst or live endpoints')
        else:
            tail.update(o['end'])
    if not tail:
        raise ValueError('empty parent set')
    parents=reduce(or_,(1<<n for n in tail),0)
    model=Shrine(Game(args.rom),args.seed,spread(parents,*args.gap),args.horizon,
                 terrain=args.terrain,drive=args.shrine_drive)
    if not 0<=args.initial_clock<1000:
        raise ValueError('specified input must begin before the first trial')
    profiles=(args.profiles if args.profiles is not None else
              gate_profiles(model.horizon,args.all_33_34,begin=1000-args.initial_clock,
                            birth=model.delay-args.initial_clock))
    if args.initial_clock:
        if any('clock' in p for p in profiles):
            raise ValueError('use initial-clock or individual profile clocks')
        profiles=[dict(p,clock=args.initial_clock) for p in profiles]
    report=select(model,parents,args.gap,profiles,scripts() if args.short else pulses())
    if args.all_33_34 is not None:
        report['all_33_34']=args.all_33_34
    report.update(wall_s=time.perf_counter()-start,terrain=args.terrain)
    print(json.dumps(report))


if __name__=='__main__':
    main()
