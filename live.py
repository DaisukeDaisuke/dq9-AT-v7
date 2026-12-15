"""Replay a video with a causally gated observation stream and inference worker.

This is a timed replay of a file, not direct capture or emulator input.
No observations beyond a field's configured end are used to infer that field.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import reduce
import json
from operator import or_
from pathlib import Path
import time

from burst import analyze
from constraints import spread
from observe import observe
from resources import Game
from rom.rom_assets import Assets
from shrine_search import Shrine


class Pipeline:
    def __init__(self,game,assets,spec,seed,start,pool):
        self.game,self.assets,self.spec=game,assets,spec
        self.seed,self.start,self.pool=seed,start,pool
        self.count=0
        self.future=None
        self.log=[]
        self.epoch=None
        last=start
        prev=-1
        for field in spec['fields']:
            if field['episode']<=prev or not last<=min(field['starts'])<field['cut']<=field['end']:
                raise ValueError('need chronological disjoint field segments')
            last=field['end']
            prev=field['episode']

    def process(self,prior,observations,log,field):
        before=None
        previous=[]
        if prior:
            previous,before=prior.result()
            if not before:
                return previous,{}
            before={k:spread(v,*field['gap']) for k,v in before.items()}
        after={}
        r=analyze(self.game,observations,log,field,self.seed,before,self.assets,
                  self.spec.get('shared',[]),after)
        r['output_s']=time.perf_counter()-self.epoch
        return previous+[r],after

    def accept(self,epoch,t,observed_map,episodes):
        self.epoch=epoch
        self.log.append(dict(t=t,map=observed_map))
        remaining=self.spec['fields']
        field=remaining[self.count]
        if t+1e-7 < field['end']:
            return False
        if field['episode']>=len(episodes):
            raise ValueError('missing map at cutoff')
        if episodes[field['episode']]['map']!=field['map']:
            raise ValueError('map mismatch')
        copy=deepcopy(episodes)
        for e in copy:
            e['samples']=[x for x in e['samples'] if x['t']<=field['end']]
        obs=dict(start=self.start,last=field['end'],episodes=copy)
        self.future=self.pool.submit(self.process,self.future,obs,self.log.copy(),field)
        self.count+=1
        return self.count==len(remaining)

    def finish(self):
        if self.count!=len(self.spec['fields']):
            raise ValueError('recording ended before configured cutoff')
        fields,entry=self.future.result()
        report=dict(fields=fields,shared=self.spec.get('shared',[]))
        if not entry:
            report['status']='no support under these hypotheses'
        elif 'to_shrine' in self.spec:
            support=spread(reduce(or_,entry.values(),0),*self.spec['to_shrine'])
            model=Shrine(self.game,self.seed,support,self.spec.get('horizon',110),self.assets)
            report['spawn']=model.search(self.spec['profiles'])
        report['decision_s']=time.perf_counter()-self.epoch
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('rom','capture','bank','config'):
        p.add_argument(arg,type=Path)
    p.add_argument('--seed',type=lambda x:int(x,0),required=True)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--hz',type=float,default=15)
    p.add_argument('--threshold',type=float,default=.65)
    p.add_argument('--unpaced',action='store_true')
    a=p.parse_args()
    begin=time.perf_counter()
    config=json.loads(a.config.read_text(encoding='utf8'))
    keys=list(dict.fromkeys(f['map'] for f in config['fields']))
    game=Game(a.rom)
    assets=Assets(a.rom)
    for key in keys:
        game.graph(key)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pipeline=Pipeline(game,assets,config,a.seed,a.start,pool)
        seconds=config['fields'][-1]['end']-a.start+1
        obs=observe(game,a.capture,a.bank,keys,a.start,seconds,a.hz,a.threshold,
                    assets=assets,listener=pipeline.accept,pace=not a.unpaced)
        report=pipeline.finish()
    report.update(preload_s=pipeline.epoch-begin,last_pts=obs['last'],
                  automatic=True,gated=not a.unpaced,hz=a.hz,
                  total_s=time.perf_counter()-begin)
    print(json.dumps(report))


if __name__=='__main__':
    main()
