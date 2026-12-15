"""Factor movement from RNG. Enumerate action scripts, NOT per-AT simulations."""
from functools import lru_cache
from itertools import product

from constraints import mask, members, tape
from geometry import Geometry
from player.movement import Motion, State
from resources import birth_guards
from rom.rom_assets import Assets


def scripts():
    # Wait, up, down, release. Plus a no-press control.
    yield 0, 0, 0
    yield from product((0, 3, 7, 12, 17), range(1, 65), range(21))


class Shrine:
    def __init__(self, game, seed, entries, horizon=110, assets=None):
        assets = assets or Assets(game.path)
        start, = (e for e in assets.entries['D04M02'] if e['source']=='D04M01')
        x, self.y, z = start['raw']
        self.initial = (x, z, start['facing'], 0)
        self.motion = Motion(assets)
        self.up, self.down = assets.dpad[:2]
        self.geo = Geometry(game.graph('D04M02'), assets)
        self.horizon = horizon
        self.entries = entries
        if not entries or horizon < 1:
            raise ValueError('no entry support or invalid horizon')
        self.raw = tape(seed, entries.bit_length() + horizon*3)
        groups = game.groups('D04M02')
        guard, = birth_guards(groups, 0, 1, {3})
        assert len(groups)==1 and guard[:3]==(30, 0, 32768)
        self.delay = groups[0]['delay'] * 1000
        self.metal = mask((self.raw >= guard[3]) & (self.raw < guard[4]))

    @lru_cache(128)
    def residue(self, n, i):
        return mask(self.raw % n == i)

    @lru_cache(50000)
    def move(self, state, key, ticks):
        s = self.motion.step(State(*state), key, ticks)
        return s.x, s.z, s.yaw, s.speed

    @lru_cache(50000)
    def choices(self, state):
        x, z, yaw, _ = state
        f, options = self.geo.options((x, self.y, z), yaw)
        return int(f), tuple(point is not None for j, point in options)

    def evaluate(self, script, ms=(33,), ticks=2, clock=0, trace=False,
                 input_delay=0, timing=None):
        """Keyed by extra consumption, values are bitsets of D04M02 entry AT."""
        if isinstance(ticks,int):
            ticks=(ticks,)
        if (not ms or min(ms)<1 or max(ms)>50 or not ticks or min(ticks)<0 or
                max(ticks)>3 or clock<0 or input_delay<0):
            raise ValueError("invalid time profile")
        if len(script)%3 or any(type(x) is not int or x<0 for x in script):
            raise ValueError("need a sequence of wait/up/down triples")
        keys=[None]*input_delay
        for j in range(0,len(script),3):
            wait,up,down=script[j:j+3]
            keys.extend([None]*wait+[self.up]*up+[self.down]*down)
        state, active, hits = self.initial, {0: self.entries}, 0
        events, worst = [], 0
        for i in range(self.horizon):
            key=keys[i] if i<len(keys) else None
            state=self.move(state,key,ticks[i%len(ticks)])
            clock += ms[i % len(ms)]
            if clock < 1000:
                continue
            f, passed = self.choices(state)
            if not passed:
                continue
            nxt = {}
            for d, bits in active.items():
                if all(passed):
                    good = bits
                elif not any(passed):
                    good = 0
                else:
                    assert f
                    good = 0
                    for j, ok in enumerate(passed):
                        if ok:
                            good |= bits & (self.residue(len(passed), j) >> (d+1))
                failed = bits ^ good
                if failed:
                    nxt[d+f] = nxt.get(d+f, 0) | failed
                if not good:
                    continue
                group = d+f+1
                if clock < self.delay:
                    nxt[group] = nxt.get(group, 0) | good
                    continue
                # FIRST birth, ordinary enemies included: no second chance.
                win = good & (self.metal >> (group+1))
                hits |= win
                if win:
                    worst = clock
                    if timing is not None:
                        timing[clock]=timing.get(clock,0)|win
                if trace:
                    for a in members(good):
                        b = a+group+1
                        events.append(dict(entry=a, update=i+1, clock=clock, B=b,
                                           raw=int(self.raw[b]), metal=bool(win & (1<<a))))
            active = nxt
            if not active:
                break
        return hits, worst, events

    def search(self, profiles, actions=None):
        best, covered, count = None, 0, 0
        # Intersect by entry across timing profiles, never by a vote.
        if not profiles:
            raise ValueError('need at least one timing profile')
        for action in scripts() if actions is None else actions:
            count += 1
            hits, times = self.entries, {}
            for profile in profiles:
                ok, t, _ = self.evaluate(action, timing=times, **profile)
                hits &= ok
                if not hits:
                    break
            if hits:
                worst=max(t for t,b in times.items() if hits & b)
                covered |= hits
                score = (-hits.bit_count(), worst, sum(action), action)
                if best is None or score < best[0]:
                    best = score, hits
        result = dict(scripts=count, profiles=profiles, entries=self.entries.bit_count(),
                      individually_covered=covered.bit_count(), common=False)
        if best:
            score, hits = best
            result.update(wait_up_down=score[-1], matched=hits.bit_count(),
                          common=hits==self.entries, worst_clock=score[1],
                          supported=list(members(hits)))
            if self.entries.bit_count() <= 100:
                result['first'] = [self.evaluate(score[-1], **p, trace=True)[2]
                                   for p in profiles]
        return result
