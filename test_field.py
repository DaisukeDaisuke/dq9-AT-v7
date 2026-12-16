"""Finite regressions independent of the user's video."""
from types import SimpleNamespace
from unittest import TestCase

from burst import Birth, Opening, signature, remaining
from constraints import interval, tape
from resources import Q
from rolling import Actor, Field


def fixture():
    op=object.__new__(Opening)
    op.entries=interval(0,100)
    op.max_updates=10
    op.raw=tape(1,150)
    op.groups=[dict(id=7,delay=3,tod=2,entries=[(1,1),(2,1)],attr=1)]
    points=[(0,0,0),(10*Q,0,0)]
    op.geo=SimpleNamespace(nodes=[{'attr':1,'adj':[1]},{'attr':1,'adj':[0]}],
                           points=points,options=lambda *args:(False,[(0,points[0])]))
    return op


def actor(node=0,slot=0):
    p=(node*10*Q,0,0)
    return Actor(Birth(node,p,7,2,1000),slot,node,p,0,0,1,0,1000,0)


class TestField(TestCase):
    def test_group_wait_and_pickup(self):
        op=fixture()
        # 1 group on each failed trial; on the third, also a species.
        u=[(1000,(0,0,4*Q),0,[]) for _ in range(3)]
        result=op.solve(u,1,{'2':2,'3':1})
        (wait,live,y),=result
        self.assertEqual((wait,y,live[0].draw),(0,7,6))
        self.assertEqual(result[wait,live,y],op.entries)

    def test_repeated_reads(self):
        op=fixture()
        a=actor()
        box=([1],None)
        first=op.explain((a,),op.entries,[box])
        self.assertTrue(first)
        self.assertNotEqual(first,op.entries)
        self.assertEqual(op.explain((a,),first,[box]),first)
        self.assertEqual(op.explain((a,),first,[box,box]),0)
        self.assertEqual(op.explain((a,),first,[([2],None)]),0)
        self.assertEqual(op.explain((a,),first,[([1],[[(1,2),(0,0)]])]),0)
        old=list(remaining(op,((0,7,2),),(1,),op.entries))
        self.assertIn(((),first),old)
        self.assertIn(((1,),op.entries),old)

    def test_single_adjacent_draw(self):
        op=fixture()
        f=object.__new__(Field)
        f.terrain=None
        f.geo,f.op,f.group=op.geo,op,{7:op.groups[0]}
        f.bearing=lambda a,b:0
        a=actor()
        b,y,bits=next(f.walk(a,5100,1,set(),2,op.entries))
        self.assertTrue(b.ready)
        self.assertEqual(y,2)
        c,y,bits=next(f.walk(b,5200,1,set(),2,bits))
        self.assertEqual((y,c.node,c.birth.node,c.state,bits),(3,1,0,2,op.entries))
        self.assertEqual(next(f.walk(b,5200,1,{1},2,bits)),(b,2,bits))

    def test_slot_order(self):
        f=object.__new__(Field)
        f.terrain=None
        states=[]
        def update(a,p,t,occupied,y,bits):
            states.append((a.slot,occupied))
            yield a,y,bits
        f.update=update
        left,right=actor()._replace(point=(26*Q,0,0)),actor(1,1)
        self.assertEqual(f.slots((left,right),(0,0,0),5000,0,7),[((right,),0,7)])
        self.assertEqual(states,[(0,{1}),(1,set())])
        f.bearing=lambda a,b:0
        renewed=f.insert((right,left.birth),(0,0,0),3100)
        self.assertEqual([a.slot for a in renewed],[0,1])

    def test_joint_calibration(self):
        p=(0,[33,34],4,12,0,0,1)
        other=(99,[33,34],4,11,0,0,0)
        self.assertEqual(signature(p,['dx','cycle']),signature(other,['dx','cycle']))
        self.assertNotEqual(signature(p,['dx','dz']),signature(other,['dx','dz']))

class TestMarker(TestCase):
    def test_disjoint(self):
        from walking import outside
        self.assertEqual(outside((0,0),[[(-4,-2),(-1,1)],[(2,4),(-1,1)]]),2)

    def test_fixed_step(self):
        from walking import propose,mismatch
        from player.movement import State
        class Motion:
            def step(self,s,key,ticks):
                return State(s.x+ticks*(key is not None),s.z,s.yaw,0)
            def touch(self,x,z):
                return 0
        start=dict(raw=[0,0,0],facing=0)
        route=propose(Motion(),start,[(10,0)]*4,[1,2],1,0,0,0)
        self.assertEqual([p.x for p in route],[0,2,3,5])
        markers=[(.19,[[(0,0),(0,0)]]),(.4,[[(5,5),(0,0)]])]
        self.assertEqual(mismatch(route,[.1,.2,.3,.4],markers,start,0),0)
