"""Track a conditional route AT floor from the same JSONL observation protocol.

Only an explicitly fresh segment can be appended. Same-map dark frames,
dialogue, menu and resume never constitute freshness on their own.
"""
import argparse
import json
from pathlib import Path
import sys

from constraints import Pairs,reduce_field,tape
from resources import Game,initial_scan_pairs


def fresh_map(previous,next_key,links,first):
    return ((previous,next_key) in links) if previous is not None else next_key in first


class Floor:
    def __init__(self,game,seed,config,stop):
        self.game=game
        self.raw=tape(seed,stop)
        self.lower=config.get('lower',0)
        if not 0<=self.lower<=stop:raise ValueError('bad starting lower')
        self.steps=[]
        self.active=None
        self.current=None
        self.links={tuple(a) for a in config.get('fresh_links',[])}
        self.first=set(config.get('fresh_first',[]))
        self.confirm=config.get('confirm',3)
        self.minimum=config.get('track_samples',3)
        self.score=config.get('score_min',.7)
        self.pending=[]
        self.error=config.get('errors_per_field',0)
        self.do_load={tuple(a) for a in config.get('confirmed_loads',[])}
        if config.get('fresh_scan_before'):
            self.lower=max(self.lower,1+2*initial_scan_pairs(game.path))
        self.seed=seed

    def transition(self,next_key,t):
        self.close()
        accept=fresh_map(self.current,next_key,self.links,self.first)
        load=self.game.load(next_key) if (self.current,next_key) in self.do_load else 0
        self.active=dict(map=next_key,frames=[],fresh=accept,load=load,first=t,last=t)
        self.current=next_key
        return self.active

    def add(self,row):
        m=row['map']
        if not (m and m['key']):
            self.pending=[]
            return
        key=m['key']
        if key==self.current:
            self.pending=[]
            self.observe(self.active,row)
            return
        if self.pending and self.pending[-1]['map']['key']!=key:self.pending=[]
        self.pending.append(row)
        if len(self.pending)>=self.confirm:
            active=self.transition(key,self.pending[0]['t'])
            for row in self.pending:self.observe(active,row)
            self.pending=[]

    def observe(self,a,row):
        a['last']=row['t']
        if not a['fresh']:return
        h=[x for x in row['hits'] if x.get('seen',0)>=self.minimum and x['score']>=self.score]
        accepted=[x for x in h if x.get('appearance_path')!='pigment_only']
        a['provisional_omitted']=a.get('provisional_omitted',0)+len(h)-len(accepted)
        h=accepted
        if h:
            a['frames'].append([x.get('options',[x['species']]) for x in h])

    def close(self):
        if self.active is None:return
        a=self.active; self.active=None
        start=self.lower+a['load']
        a['floor_before_spawns']=start
        obs=a.pop('frames')
        if obs:
            p=Pairs(self.game,a['map'],self.raw)
            s=reduce_field(p,obs,start,self.error)
            self.lower=s['lower']
            a['samples']=len(obs)
            a['pairs']=s['pairs']
        else:
            self.lower=start
        a['floor_end']=self.lower
        self.steps.append(a)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('rom',type=Path)
    cli.add_argument('config',type=Path)
    cli.add_argument('--seed',type=lambda x:int(x,0),required=True)
    cli.add_argument('--stop',type=int,default=100000)
    a=cli.parse_args()
    config=json.loads(a.config.read_text(encoding='utf8'))
    f=Floor(Game(a.rom),a.seed,config,a.stop)
    i=0
    for line in sys.stdin:
        f.add(json.loads(line))
        while i<len(f.steps):
            print(json.dumps(f.steps[i]),flush=True)
            i+=1
    f.close()
    while i<len(f.steps):
        print(json.dumps(f.steps[i]),flush=True)
        i+=1
    print(json.dumps(dict(seed=a.seed,floor_end=f.lower,conditional=True)),flush=True)


if __name__=='__main__':
    main()
