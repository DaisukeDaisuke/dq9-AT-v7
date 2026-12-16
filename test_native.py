import os
from random import Random
import unittest

from burst import Opening
from constraints import interval
from native_field import NativeField
from resources import Game,Q
from rolling import Field
from rom.rom_assets import Assets


@unittest.skipUnless(os.getenv('ROM') and os.getenv('DQ9_FIELD_LIB'),
                     'set ROM and Clang-built DQ9_FIELD_LIB')
class TestNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game=Game(os.environ['ROM'])
        cls.assets=Assets(cls.game.path)

    def test_full_branch_equivalence(self):
        g=self.game;assets=self.assets
        rng=Random(171)
        for key in ('F05','F06'):
            op=Opening(g,key,0x32741,0,514,max_updates=420,assets=assets)
            config=dict(ticks=[2,2,3],effective_ms=[33,34,33])
            py=Field(op,assets,g,key,config)
            native=NativeField(op,assets,g,key,config)
            for i in range(6):
                tod=i%2
                op.entries=interval(i+2,514-i*11)
                j=rng.randrange(len(op.geo.points))
                x,h,z=op.geo.points[j]
                yaw=rng.randrange(25736)
                trajectory=[]
                for t in range(287):
                    p=(x+t*(170-20*i),h,z+t*(50-32*i))
                    extra_dt=([1,0,0,0,0][t%5] if i%2 else 0)
                    # Region tests, collisions, discovery and partial
                    # cohort bitsets; species and pool come from game ROM.
                    dt=33+extra_dt
                    args=(dt,p,yaw,[])
                    if t%17==0:args=(*args,rng.choice((1,2,3)))
                    trajectory.append(args)
                schedule={'33':2,'90':1,'181':2}
                actual=native.solve(trajectory,tod,schedule)
                expected=py.solve(trajectory,tod,schedule)
                self.assertEqual(actual,expected)
                # A positive observation may keep one actor while rejecting
                # others with the same motion but a different R[B].
                if expected:
                    for st in expected:
                        actors=st[1]
                        if not actors:continue
                        a=actors[0]
                        area=[[(a.point[0]/Q-.5,a.point[0]/Q+.5),(a.point[2]/Q-.5,a.point[2]/Q+.5)]]
                        group=next(g for g in op.groups if g['id']==a.group)
                        types=[t for t,_ in group['entries']][:2]
                        last=trajectory[-1]
                        trajectory[-1]=(*last[:3],[[(types,area)]],*last[4:])
                        self.assertEqual(native.solve(trajectory,tod,schedule),py.solve(trajectory,tod,schedule))
                        break
            self.assertEqual(native.work,py.work)
            self.assertEqual(native.peak,py.peak)

    def test_explicit_clock_node_and_party(self):
        g=self.game
        o=Opening(g,'F06',0x32741,20,178,max_updates=220,assets=self.assets)
        cfg=dict(actor_ground=True)
        a=Field(o,self.assets,g,'F06',cfg)
        b=NativeField(o,self.assets,g,'F06',cfg)
        x,y,z=o.geo.points[11]
        route=[]
        for i in range(186):
            v=(x-225*i,y,z-324*i)
            # Explicit effective-time and location records are not inferred
            # from video time, and an optional follower moves separately.
            route.append((33,v,17000,[],2,31 if i%3==0 else 34,
                          o.geo.follow(v,11,0x1200),((v[0]+18000,y,v[2]+21000),)))
        expected=a.solve(route,1)
        self.assertTrue(expected)
        self.assertEqual(expected,b.solve(route,1))

    def test_dpad_generation_phase(self):
        from shrine_search import Shrine
        drive=dict(speed=80,input_lag=1,initial_key='up',yaw=12868,
                   generation_before_move=True,height=1065)
        m=Shrine(self.game,1,interval(10,90),105,self.assets,True,drive)
        for keys in ((0,0,0),(0,12,1),(4,9,0,3,16,2),(0,36,16)):
            for ms in ((33,),(33,33,34)):
                a,at,_=m.evaluate(keys,ms,clock=400)
                b,bt,_=m.evaluate(keys,ms,clock=400,trace=True)
                self.assertEqual((a,at),(b,bt))
