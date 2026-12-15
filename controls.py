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
        if success==parents:
            report['recommended']=score[-1]
    return report


def reverse(bits,lo,hi):
    # Union of right shifts by lo..hi, clipped below zero.
    return spread(bits,0,hi-lo)>>hi


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rom',type=Path)
    cli.add_argument('inference',type=Path)
    cli.add_argument('--seed',required=True,type=lambda x:int(x,0))
    cli.add_argument('--gap',type=int,nargs=2,required=True)
    cli.add_argument('--profiles',type=json.loads,required=True)
    cli.add_argument('--horizon',type=int,default=110)
    cli.add_argument('--short',action='store_true')
    args=cli.parse_args()
    start=time.perf_counter()
    o=json.loads(args.inference.read_text(encoding='utf8'))
    if 'status' in o:
        raise ValueError('no support at final field')
    tail=o['fields'][-1]['end_A'] if 'fields' in o else o['end']
    if not tail:
        raise ValueError('empty parent set')
    parents=reduce(or_,(1<<n for n in tail),0)
    model=Shrine(Game(args.rom),args.seed,spread(parents,*args.gap),args.horizon)
    report=select(model,parents,args.gap,args.profiles,scripts() if args.short else pulses())
    report.update(wall_s=time.perf_counter()-start)
    print(json.dumps(report))


if __name__=='__main__':
    main()
