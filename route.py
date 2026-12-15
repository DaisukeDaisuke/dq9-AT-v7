"""Ordered clips in one run. A cut by itself is not a new field."""
import argparse
import json
from pathlib import Path
import time

from dq9 import infer
from observe import observe
from resources import Game


def combine(results):
    episodes = []
    previous_end = -1
    for offset, fresh, result in results:
        if offset+result['start'] <= previous_end:
            raise ValueError('overlapping or reversed clip order')
        previous_end = result['last'] + offset
        for e in result['episodes']:
            moved = [dict(s,t=s['t']+offset) for s in e['samples']]
            if not fresh and episodes and e['map']==episodes[-1]['map']:
                episodes[-1]['samples'].extend(moved)
                episodes[-1]['last'] = e['last']+offset
            else:
                episodes.append(dict(e,first=e['first']+offset,last=e['last']+offset,
                                     samples=moved))
            fresh = False
    return dict(kind='proposals',episodes=episodes,last=previous_end)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom')
    p.add_argument('bank')
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--seed',type=lambda s:int(s,0),required=True)
    p.add_argument('--lower',type=int,default=0)
    args = p.parse_args()
    game = Game(args.rom)
    clips = json.loads(args.manifest.read_text(encoding='utf8'))
    args.output.mkdir(exist_ok=False)
    begin = time.perf_counter()

    def save(path,record):
        path.write_text(json.dumps(record, ensure_ascii=False,indent=2,
                                   default=lambda x:x.item()),encoding='utf8')

    results = []
    for i,c in enumerate(clips):
        with (args.output/f'{i}.jsonl').open('x') as log:
            obs = observe(game,args.manifest.parent/c['file'],args.bank,c['maps'],
                          c.get('start',0),c['seconds'],c.get('hz',6),
                          c.get('threshold',.65),log,c.get('titles',False))
        save(args.output/f'{i}.json',obs)
        results.append((c['offset'],c.get('fresh',False),obs))
        all_obs = combine(results)
        save(args.output/'observations.json',all_obs)
        print(i,[(e['map'],len(e['samples'])) for e in obs['episodes']],flush=True)
    report = infer(game,all_obs,args.seed,args.lower)
    report['wall_s'] = time.perf_counter()-begin
    save(args.output/'result.json',report)
    print(report['floor_end'])


if __name__=='__main__':
    run()
