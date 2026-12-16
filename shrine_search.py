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
    def __init__(self, game, seed, entries, horizon=110, assets=None, terrain=False, drive=None):
        assets = assets or Assets(game.path)
        start, = (e for e in assets.entries['D04M02'] if e['source']=='D04M01')
        x, self.y, z = start['raw']
        self.initial = (x, z, start['facing'], 0)
        self.drive=drive
        self.prepared={}
        if drive:
            if not 0<=drive.get('input_lag',0)<=8 or not 0<=drive.get('speed',0)<=0x320:
                raise ValueError('bad D-pad handoff')
            self.initial=(x,z,drive.get('yaw',start['facing']),drive.get('speed',0))
        self.terrain=None
        if terrain:
            from rom.terrain import load_terrain
            self.terrain=load_terrain(game.path,'D04M02')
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
    def choices(self, state, y=None):
        x, z, yaw, _ = state
        f, options = self.geo.options((x, self.y if y is None else y, z), yaw)
        return int(f), tuple(point is not None for j, point in options)

    @lru_cache(50000)
    def dpad_move(self,state,key,previous,ticks):
        target=previous if key is None else key
        s=self.motion.step(State(*state),target,ticks,run=key is not None,instant_target=True)
        return (s.x,s.z,s.yaw,s.speed),target

    def motion_rows(self,script,ticks,input_delay):
        state=self.initial
        target=state[2]
        keys=[]
        if self.drive:
            initial=self.drive.get('initial_key')
            initial={None:None,'up':self.up,'down':self.down}[initial]
            if initial is not None:target=initial
            keys.extend([initial]*self.drive.get('input_lag',0))
        keys.extend([None]*min(input_delay,max(0,self.horizon-len(keys))))
        for j in range(0,len(script),3):
            for length,key in zip(script[j:j+3],(None,self.up,self.down)):
                keys.extend([key]*min(length,max(0,self.horizon-len(keys))))
        y=self.y
        for i in range(self.horizon):
            ticks_i=ticks[i%len(ticks)]
            key=keys[i] if i<len(keys) else None
            if self.drive:
                state,target=self.dpad_move(state,key,target,ticks_i)
            else:
                state=self.move(state,key,ticks_i)
            if self.terrain:
                y=self.floor(state,y)
                if y is None:break
            yield state,y

    def generation_rows(self,script,ticks,input_delay):
        path=self.motion_rows(script,ticks,input_delay)
        if not self.drive or not self.drive.get('generation_before_move'):
            yield from path
            return
        # The field clock can advance before this frame's visible movement.
        # Initial p is the already-settled handoff, not a forced snap to a
        # later animation. Stop on a wall instead of guessing sliding.
        y=self.drive.get('height')
        if y is None:y=self.floor(self.initial,self.y) if self.terrain else self.y
        if y is None:return
        yield self.initial,y
        for i,state in enumerate(path,2):
            if i>self.horizon:break
            yield state

    @lru_cache(256)
    def motion_trace(self,script,ticks,input_delay):
        return tuple(self.choices(state,y if self.terrain else None)
                     for state,y in self.generation_rows(script,ticks,input_delay))

    @lru_cache(50000)
    def floor(self,state,height):
        x,z,_,_=state
        y=self.terrain.ground((x,height,z))
        if y is None or self.terrain.near_wall(x,y,z):return None
        return y

    @lru_cache(32)
    def times(self,ms,clock):
        result=[]
        for i in range(self.horizon):
            clock+=ms[i%len(ms)]
            result.append(clock)
        return tuple(result)

    @lru_cache(4096)
    def program(self,gates,times):
        # Fold known deterministic failures, including group-wait rolls.
        # A mixed fallback is a cut: its modulus depends on that path's Y.
        offset=0
        program=[]
        for (fallback,passed),t in zip(gates,times):
            if t<1000 or not passed:
                continue
            if not any(passed):
                offset+=fallback
                continue
            if all(passed):
                if t<self.delay:
                    offset+=fallback+1
                    continue
                program.append((offset+fallback,(),t))
                break
            if not fallback:
                raise ValueError('non-deterministic direct choice')
            program.append((offset+1,passed,t if t>=self.delay else 0))
            offset=0
        return tuple(program)

    @lru_cache(4096)
    def resolve(self,program):
        current={0:self.entries}
        end={}
        for advance,options,clock in program:
            nxt={}
            for used,bits in current.items():
                d=used+advance
                hit=bits
                if options:
                    hit=0
                    for i,ok in enumerate(options):
                        if ok:
                            hit |= bits & (self.residue(len(options),i)>>d)
                    miss=bits^hit
                    if miss:
                        nxt[d]=nxt.get(d,0)|miss
                if not hit:
                    continue
                if not clock:
                    nxt[d+1]=nxt.get(d+1,0)|hit
                else:
                    matched=hit & (self.metal>>(d+2))
                    if matched:
                        end[clock]=end.get(clock,0)|matched
            if not nxt:
                break
            current=nxt
        return tuple(end.items())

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
        if not trace:
            key=tuple(script),tuple(ticks),input_delay
            gates=self.prepared.get(key)
            if gates is None:gates=self.motion_trace(*key)
            events=self.resolve(self.program(gates,self.times(tuple(ms),clock)))
            hit=worst=0
            for t,bits in events:
                hit |= bits
                worst=max(worst,t)
                if timing is not None:
                    timing[t]=timing.get(t,0)|bits
            return hit,worst,[]
        active,hits={0:self.entries},0
        events,worst=[],0
        for i,(state,y) in enumerate(self.generation_rows(tuple(script),tuple(ticks),input_delay)):
            clock += ms[i % len(ms)]
            if clock < 1000:
                continue
            f, passed = self.choices(state,y if self.terrain else None)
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
