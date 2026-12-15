"""Run ROM/video extraction, an unbounded floor and optional bounded search."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from functools import reduce
from operator import or_

from constraints import Pairs, interval, members, reduce_field, slide, spread, tape
from resources import Game
from shrine_search import Shrine


def infer(game, observations, seed, lower=0, stop=100000, plan=None):
    if not observations['episodes']:
        raise ValueError('no confirmed map segments; check image layout and map list')
    if not 0 <= lower <= stop:
        raise ValueError('invalid lower bound')
    raw = tape(seed, stop)
    report = dict(seed=seed, kind=observations.get('kind','unverified'),
                  assumptions='same seed; fresh fields; distinct positive boxes',
                  floor_start=lower, steps=[])
    if plan:
        if len(plan['fields']) != len(observations['episodes']):
            raise ValueError('one gap record required per field')
        at = interval(lower, plan['upper'])
        report['window_only'] = True
    for i,e in enumerate(observations['episodes']):
        key = e['map']
        frames = [s['boxes'] for s in e['samples']]
        errors = e.get('errors', 0)
        if e.get('load', False):
            if e.get('resume', False):
                raise ValueError('do not assume a load on battle return')
            load = game.load(key)
        else:
            load = 0
        if key not in game.ids:
            raise ValueError(f'unknown map {key}')
        pairs = Pairs(game, key, raw) if any(frames) else None
        step = reduce_field(pairs, frames, lower+load, errors)
        step.update(map=key, load=load, errors=errors, samples=len(frames))
        lower = step['lower']
        if plan:
            limits = plan['fields'][i]
            a,b = limits['gap']
            entries = spread(at, load+a, load+b)
            if 'total' in limits:
                if any(frames):
                    raise ValueError('total-only fields must have no box constraints')
                at = spread(entries, *limits['total'])
            else:
                relation = slide(pairs, frames, entries, limits['before'],
                                 limits['between'], limits['after'], errors)
                at = reduce(or_, relation.values(), 0)
                if plan.get('trace'):
                    step['relation'] = [dict(Y=y, tail=d, end=list(members(bits)))
                                        for (y,d),bits in sorted(relation.items())]
            step.update(n_entry=entries.bit_count(), n_end=at.bit_count())
        report['steps'].append(step)
    report['floor_end'] = lower
    if plan:
        report['end'] = list(members(at))
        if not at:
            report['status'] = 'inconsistent window or observations'
        elif 'to_shrine' in plan:
            support = spread(at, *plan['to_shrine'])
            report['spawn'] = Shrine(game, seed, support, plan.get('horizon',110)).search(
                plan['profiles'])
    return report


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rom', type=Path)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('video','infer','spawn'):
        q = sub.add_parser(name)
        q.add_argument('--seed', type=lambda x:int(x,0), required=True)
        if name=='spawn':
            q.add_argument('entry', nargs='+', type=int)
            q.add_argument('--profiles', type=json.loads, default=[dict(ms=[33])])
            q.add_argument('--horizon', type=int, default=110)
            continue
        q.add_argument('source', type=Path)
        q.add_argument('--lower', type=int, default=0)
        q.add_argument('--stop', type=int, default=100000)
        q.add_argument('--plan', type=Path)
        if name=='video':
            q.add_argument('--bank', type=Path, required=True)
            q.add_argument('--maps', nargs='+', default=['F05','F06'])
            q.add_argument('--start', type=float, default=0)
            q.add_argument('--seconds', type=float, required=True)
            q.add_argument('--hz', type=float, default=6)
            q.add_argument('--threshold', type=float, default=.70)
            q.add_argument('--save', type=Path, required=True)
            q.add_argument('--log', type=Path)
    args = p.parse_args()
    started = time.perf_counter()
    game = Game(args.rom)
    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))
    def encode(obj):
        return json.dumps(obj, ensure_ascii=False, indent=2, default=lambda x:x.item())
    if args.command=='spawn':
        bits = reduce(or_, (interval(a,a) for a in args.entry))
        result = Shrine(game,args.seed,bits,args.horizon).search(args.profiles)
    else:
        if args.command=='video':
            from observe import observe
            with args.log.open('x',encoding='utf-8') if args.log else nullcontext() as log:
                obs = observe(game,args.source,args.bank,args.maps,args.start,
                              args.seconds,args.hz,args.threshold,log)
            with args.save.open('x',encoding='utf-8') as fp:
                fp.write(encode(obs))
        else:
            obs = load(args.source)
        result = infer(game, obs, args.seed, args.lower, args.stop,
                       load(args.plan) if args.plan else None)
        if 'last' in obs:
            result['last_video_s'] = obs['last']
    result['wall_s'] = time.perf_counter()-started
    print(encode(result))


if __name__=='__main__':
    run()
