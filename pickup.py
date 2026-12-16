"""JPN ordinary sites, first revisit that can affect AT (chapter 44).

Assumptions: exact initial draw locations, no harvesting or re-initialization,
no time contributions outside the listed calls, special slots disabled.
After the initial pass and before revisit 60 only 30-minute sites can redraw
(at revisit 30). Their fullness follows from the same initial RNG tape.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from constraints import tape
from rom.rom_assets import narc, nitro, script


@lru_cache(8)
def metadata(path):
    data=Path(path).read_bytes()
    files=dict(narc(data[slice(*nitro(data)['data/scenario/flditem.pac'])]))
    bias={v[0]:v[1:] for op,v in script(files['fldbias.bin']) if op==103}
    tables=[{} for _ in range(8)]
    for name,blob in files.items():
        if not name.startswith('F') or not name.endswith('flditem.bin'):
            continue
        for op,v in script(blob):
            if op!=102 or v[0]>=98:
                continue
            if v[2]!=1:
                raise ValueError('unsupported flag-gated ordinary site')
            for i,table in enumerate(tables):
                values=(v[5:8] if v[4]==8 else bias[v[4]][i*3:i*3+3])
                if v[0] in table or len(values)!=3:
                    raise ValueError('invalid ordinary site table')
                table[v[0]]=tuple(values)
    for table in tables:
        if len(table)!=87 or sum(period==30 for period,_,_ in table.values())!=31:
            raise ValueError('unsupported site data')
    return tables


def first_pass(table,raw,start,skips):
    if any(j not in {str(i) for i in table} or type(n) is not int or n<0
           for j,n in skips.items()):
        raise ValueError('invalid extra draws between initial sites')
    d=start
    free=[]
    for j,(period,minimum,capacity) in sorted(table.items()):
        d+=skips.get(str(j),0)
        if d+2>=len(raw):
            raise ValueError('initial pass beyond entry range')
        count=max(minimum,int(raw[d+1])%(capacity+1))
        # d+2 chooses a starting position even if the addition is zero.
        # Which positions were set does not affect fullness without harvesting.
        if period==30 and count<capacity:
            free.append(j)
        d+=2
    return d,tuple(free)


class Sweep:
    def __init__(self,path,seed,params,upper):
        if not params.get('no_harvest') or not params.get('special_off'):
            raise ValueError('requires no harvesting and inactive special slots')
        raw=tape(seed,upper)
        index=params['spring_draw']
        start=params['first_at']
        if not 1<=index<=start<=upper:
            raise ValueError('initial order: spring, then first ordinary scan')
        self.spring=int(raw[index])%8
        if params.get('spring',self.spring)!=self.spring:
            raise ValueError('spring inconsistent with seed and draw number')
        self.start=(params['visit'],params['next_site'],float(np.float32(params['elapsed_s'])))
        visit,j,age=self.start
        if not 1<=visit<60 or not 0<=j<100 or not 0<=age<=60:
            raise ValueError('first-revisit clock range')
        if j and age>=60:
            raise ValueError('unexpected second reset within active scan')
        self.end,self.free=first_pass(metadata(path)[self.spring],raw,start,params.get('skips',{}))
        self.minimum=self.end+2*sum((visit,j)>(30,k) for k in self.free)

    @lru_cache(1024)
    def advance(self,phase,steps):
        visit,j,age=phase
        age=np.float32(age)
        draws=[]
        for update,dt in enumerate(steps,1):
            if not 0<=dt<=50:
                raise ValueError('invalid effective ms')
            age+=np.float32(dt)/np.float32(1000)
            if age<60 and j==0:
                continue
            if visit>=60:
                raise ValueError('revisit 60 needs additional fullness history')
            if age>=60:
                age=np.float32(0)
            if visit==30 and j in self.free:
                draws.append((update,j))
            j+=1
            if j==100:
                visit+=1
                j=0
        return (visit,j,float(age)),tuple(draws)


def effective(updates,spec):
    period=spec.get('effective_ms')
    return tuple(u[5] if len(u)>5 else period[i%len(period)] if period else u[0]
                 for i,u in enumerate(updates))
