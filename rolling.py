"""Conditional low-strength, free-floor moving-field branch for F05 and F06.

The bitset is indexed by Z. A change in held node, spawned slot, clock or
reader offset creates a different key; only identical keys union their Z.
"""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
from struct import unpack_from

from geometry import advance, dist, norm, sub
from player.movement import Motion, TAU
from resources import Q
from rom.rom_assets import nitro


@lru_cache(4)
def behaviours(path):
    rom=Path(path).read_bytes()
    data=rom[slice(*nitro(rom)['data/prm/fld_mons_data.bin'])]
    pos,rules=16,{}
    while pos+4<=len(data):
        tag,=unpack_from('<I',data,pos)
        if tag==0xffffffff:
            break
        if tag&65535==101:
            sp,word=unpack_from('<I8xI',data,pos+8)
            rules[sp]=tuple((word>>shift)&7 for shift in (0,3,6,9,12))
        pos+=4+data[pos+2]*4
    return rules


class Actor(NamedTuple):
    birth: object
    slot: int
    node: int  # currently held graph index, not birth node
    point: tuple
    yaw: int
    aim: int
    state: int
    previous: int
    entered: int
    detect: int
    blocked: bool = False
    ready: bool = False
    goal: tuple = ()
    speed: int = 0

    @property
    def draw(self):
        return self.birth.draw

    @property
    def group(self):
        return self.birth.group


class UnsupportedFieldModel(ValueError):
    """This field or its ROM response table needs a separate model."""


class Field:
    def __init__(self,opening,assets,game,key,spec):
        if key not in ('F05','F06'):
            raise UnsupportedFieldModel('moving model restricted to F05/F06')
        self.op=opening
        self.geo=opening.geo
        self.motion=Motion(assets)
        self.spec=spec
        self.terrain=None
        if spec.get('actor_ground',False):
            from rom.terrain import load_terrain
            self.terrain=load_terrain(game.path,key)
        self.ticks=spec.get('ticks',2)
        self.effective=spec.get('effective_ms')
        if self.effective is not None and (not self.effective or
                any(type(n) is not int or not 0<=n<=50 for n in self.effective)):
            raise ValueError('invalid effective-ms cycle')
        if not isinstance(self.ticks,int):
            if not self.ticks or any(n not in (0,1,2,3) for n in self.ticks):
                raise ValueError('bad tick cycle')
        elif self.ticks not in (0,1,2,3):
            raise ValueError('bad tick count')
        self.step_ticks=2
        self.near=spec.get('contact_q12',4096)
        self.table=behaviours(game.path)
        self.group={g['id']:g for g in opening.groups}
        self.rules={}
        for g in opening.groups:
            unique={}
            for sp,w in g['entries']:
                mode,level,detect,_,low=self.table[sp]
                if mode!=1 or level>3 or detect>4 or low>1:
                    raise UnsupportedFieldModel('unmodeled actor behaviour')
                key=(level,detect,low)
                unique[key]=unique.get(key,0)|opening.species(g['id'],sp)
            self.rules[g['id']]=unique
        self.peak=0
        self.work=0

    def bearing(self,here,target):
        dx,_,dz=norm(sub(target,here))
        return self.motion.bearing(dx,dz)

    def insert(self,actors,p,start):
        if not actors or isinstance(actors[-1],Actor):
            return actors
        old=actors[:-1]
        slot=min(set(range(12))-{a.slot for a in old})
        b=actors[-1]
        q=b.point
        if self.terrain:
            y=self.terrain.ground(q)
            if y is not None:q=(q[0],y,q[2])
        # At birth the heading uses the selected point, before altitude snap.
        heading=self.bearing(b.point,p)
        a=Actor(b,slot,b.node,q,heading,heading,0,-1,start,0)
        i=sum(v.slot<slot for v in old)
        return old[:i]+(a,)+old[i:]

    def discover(self,a,p,mode):
        if not mode:
            return False
        distance=dist(a.point,p)
        radius=14336 if mode in (1,3) else 30720
        if mode>=3:
            return distance<radius
        if not 0<distance<=radius:
            return False
        si,co=map(int,self.geo.trig[(a.aim%TAU)*Q//TAU])
        dx,_,dz=sub(p,a.point)
        return (dx*si+dz*co)>0xb50*distance

    @lru_cache(65536)
    def move(self,a,ticks):
        if not a.speed and a.aim == a.yaw:
            return a
        yaw,dx,dz=self.motion.travel(a.yaw,a.aim,a.speed,151 if a.state==4 else 808,ticks)
        x,h,z=a.point
        position=x+dx,h,z+dz
        if self.terrain and a.speed:
            y=self.terrain.ground(position)
            if y is not None:position=(x+dx,y,z+dz)
        return a._replace(point=position,yaw=yaw)

    def idle(self,a,t,blocked=False):
        return a._replace(state=1,previous=a.state,entered=t,detect=t,
                          speed=0,blocked=blocked,goal=())

    def walk(self,a,t,level,occupied,y,bits):
        # At the first ordinary selection target the held node WITHOUT
        # drawing. On recovery from a pursuit reset to nearest in 3D.
        recovery=a.previous in (4,5,6)
        if recovery:
            nodes=[min(range(len(self.geo.points)),key=lambda j:dist(a.point,self.geo.points[j]))]
            draw=False
        elif not a.ready:
            if a.node in occupied:
                yield a,y,bits
                return
            nodes=[a.node]
            draw=False
        else:
            attr=self.group[a.group]['attr']
            nodes=[j for j in self.geo.nodes[a.node]['adj'] if j not in occupied and
                   (not self.geo.nodes[j]['attr'] or self.geo.nodes[j]['attr']&attr)]
            if not nodes:
                yield a,y,bits
                return
            draw=True
        for i,j in enumerate(nodes):
            subbits=bits & (self.op.modulo(len(nodes),i)>>(y+1)) if draw else bits
            if not subbits:
                continue
            b=a._replace(node=j,ready=True,blocked=False)
            target=self.geo.points[j]
            if dist(a.point,target)>=Q:
                b=b._replace(state=2,previous=1,entered=t,goal=target,
                             aim=self.bearing(a.point,target),speed=(0,154,230,450)[level])
            yield b,y+int(draw),subbits

    def update(self,a,p,t,occupied,y,bits):
        a=self.move(a,self.step_ticks)
        age=t-a.entered
        if a.state==0:
            yield self.idle(a,t) if age>1000 else a,y,bits
            return
        if a.state in (4,5):
            distance=dist(a.point,p)
            if 0<distance<self.near or (a.state==4 and distance>30720):
                a=self.idle(a,t,True)
            elif a.state==4:
                a=a._replace(aim=self.bearing(a.point,p))
            elif dist(a.point,a.goal)<6144:
                a=self.idle(a,t)
            yield a,y,bits
            return
        notice=a.state in (1,2) and t-a.detect>=2000 and not a.blocked
        walk=a.state==1 and age>4000
        # Defer reading the species until it can affect the next state.
        if a.state==1 and not walk and (not notice or dist(a.point,p)>30720):
            yield a,y,bits
            return
        if a.state==10 and age<=225:
            yield a,y,bits
            return
        outcomes={}
        for (level,mode,low),which in self.rules[a.group].items():
            ok=bits & (which>>a.draw)
            if not ok:
                continue
            b=a
            if notice and self.discover(a,p,mode):
                b=a._replace(state=10,previous=a.state,entered=t,speed=0,aim=self.bearing(a.point,p))
            elif a.state==10:
                dest=() if low else advance(a.point,norm(sub(p,a.point)),10*Q)
                b=a._replace(state=4 if low else 5,previous=10,entered=t,
                             aim=self.bearing(a.point,p),goal=dest,speed=450,ready=True)
            elif walk:
                for c,d,v in self.walk(a,t,level,occupied,y,ok):
                    outcomes[c,d]=outcomes.get((c,d),0)|v
                continue
            elif a.state==2:
                dx,_,dz=sub(a.goal,a.point)
                if dx*dx+dz*dz<Q*Q:
                    b=self.idle(a,t)._replace(detect=a.detect)
                else:
                    b=a._replace(aim=self.bearing(a.point,a.goal))
            outcomes[b,y]=outcomes.get((b,y),0)|ok
        for (b,d),ok in outcomes.items():
            yield b,d,ok

    def slots(self,actors,p,t,y,bits,party=()):
        partial=[((),y,bits)]
        for i,a in enumerate(actors):
            nxt=[]
            rest={v.node for v in actors[i+1:]}
            for done,d,ok in partial:
                occupied=rest|{v.node for v in done}
                for b,j,v in self.update(a,p,t,occupied,d,ok):
                    # Despawn now; a later slot must not see the old node.
                    visible=b.state in (8,9) or any(
                        max(abs(x-z) for x,z in zip(b.point,q))<=25*Q for q in (p,*party))
                    nxt.append((done+(b,) if visible else done,j,v))
            partial=nxt
        return partial

    def solve(self,updates,tod,extra=None):
        frontier={(0,(),0):self.op.entries}
        t=clock=0
        if len(updates)>self.op.max_updates:
            raise ValueError('too many updates')
        for index,step in enumerate(updates,1):
            dt,p,yaw,observations=step[:4]
            self.peak=max(self.peak,len(frontier))
            self.work+=len(frontier)
            effective=(step[5] if len(step)>5 else dt if self.effective is None else
                       self.effective[(index-1)%len(self.effective)])
            if not 0<=effective<=1000:raise ValueError('unsupported effective clock')
            clock+=dt
            t+=effective
            self.step_ticks=(step[4] if len(step)>4 else self.ticks if isinstance(self.ticks,int)
                             else self.ticks[(index-1)%len(self.ticks)])
            party=step[7] if len(step)>7 else ()
            dest={}
            for (wait,actors,y),bits in frontier.items():
                for (w,born,d),support in self.op.successors(p,yaw,tod,clock,wait+dt,actors,y,bits,
                                                             step[6] if len(step)>6 else None,party):
                    cohort=self.insert(born,p,t-effective)
                    if extra:
                        d+=extra.get(str(index),0)
                    if d+12>=len(self.op.raw)-self.op.entries.bit_length():
                        raise ValueError("draw tape too short")
                    for after,j,b in self.slots(cohort,p,t,d,support,party):
                        for boxes in observations:
                            b=self.op.explain(after,b,boxes)
                            if not b:
                                break
                        if b:
                            key=w,after,j
                            dest[key]=dest.get(key,0)|b
            frontier=dest
            if not frontier:
                break
        return frontier
