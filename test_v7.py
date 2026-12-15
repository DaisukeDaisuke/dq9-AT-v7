"""Pure finite checks plus opt-in ROM regressions. No files written."""
import itertools
import os
from functools import reduce
from operator import or_
import random
import unittest

from constraints import demands, interval, members, Pairs, reduce_field, slide, spread, tape
from resources import Game, initial_scan_pairs
from shrine_search import Shrine


class Tiny:
    def __init__(self, draws):
        self.draws = draws
        self.raw = range(151)

    def possible(self, sp):
        return self.draws[sp]


class TestPairs(unittest.TestCase):
    def test_repeat_and_ambiguity(self):
        self.assertEqual(demands([[[1,2]], [[2],[2]]]), ((2,2),))
        self.assertEqual(set(demands([[[1],[2]]], 1)), {(1,), (2,)})
        self.assertEqual(demands([[[1]],[[1]]], 1), ((1,),))
        self.assertEqual(demands([[[1]],[[1]]], 2), ((),))

    def test_nonoverlap(self):
        p = Tiny({1:1<<2, 2:(1<<3)|(1<<5)})
        self.assertEqual(reduce_field(p, [[[1],[2]]], 0)['lower'], 5)
        self.assertEqual(reduce_field(p, [[[1],[1]]], 0)['lower'], 151)

    def test_every_gap(self):
        for i in range(10):
            for j in range(i,20):
                self.assertEqual(spread(13,i,j),reduce(or_, (13<<d for d in range(i,j+1))))

    def test_independent_bruteforce(self):
        rng = random.Random(11)
        for _ in range(100):
            p = Tiny({s:rng.getrandbits(23) for s in (1,2)})
            frames = [[[1],[2]], [[1],[1]]]
            all_end = []
            expected = set()
            for order in ((1,1,2),(1,2,1),(2,1,1)):
                for b,c,d in itertools.combinations(range(2,23),3):
                    if c-b<2 or d-c<2:
                        continue
                    if not all(p.draws[sp] & 1<<j for sp,j in zip(order,(b,c,d))):
                        continue
                    all_end.append(d)
                    for z in range(4):
                        if 2<=b-z<=4 and c-b<=5 and d-c<=5:
                            for tail in (1,2):
                                expected.add((z,d,d+tail))
            self.assertEqual(reduce_field(p,frames,0)['lower'],min(all_end,default=151))
            got = slide(p,frames,interval(0,3),(0,2),(0,3),(1,2))
            found = {(a-y,a-t,a) for (y,t),bits in got.items() for a in members(bits)}
            self.assertSetEqual(expected,found)

    def test_cover(self):
        from tracks import cover
        a,b = [[(0,1),(0,1)]],[[(9,10),(0,1)]]
        self.assertEqual(cover([(1,a),(1,b),(3,b)],7),2)
        self.assertEqual(cover([(1,a),(2,b)],7),2)
        self.assertEqual(cover([(1,None),(2,b)],7),1)
        self.assertEqual(cover([(1,a),(2,b)],8),1)

    def test_clips(self):
        from route import combine
        obs=dict(start=0,last=5,episodes=[dict(map='F01',first=1,last=4,samples=[])])
        self.assertEqual(len(combine([(0,False,obs),(10,False,obs)])['episodes']),1)
        self.assertEqual(len(combine([(0,False,obs),(10,True,obs)])['episodes']),2)
        with self.assertRaises(ValueError):
            combine([(0,False,obs),(4,False,obs)])

    def test_tape(self):
        self.assertEqual(int(tape(1,1)[1]),16838)


@unittest.skipUnless(os.getenv('ROM'), 'set ROM to enable Japanese ROM integration')
class TestROM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = Game(os.environ['ROM'])

    def test_initial(self):
        from dq9 import infer
        self.assertEqual(initial_scan_pairs(self.game.path),87)
        obs=dict(fresh_scan_before=True,episodes=[dict(map='M01',samples=[])])
        self.assertEqual(infer(self.game,obs,1,150)['floor_end'],175)
        self.assertEqual(infer(self.game,obs,1,300)['floor_end'],300)

    def test_zone(self):
        self.assertEqual(self.game.load('D04M02'),1)
        p = Pairs(self.game,'D04M02',tape(1,1000))
        self.assertEqual(list(members(p.possible(3))),[i for i in range(2,1001) if p.raw[i]>=30721])

    def test_first_only(self):
        s = Shrine(self.game,1,1<<34)
        self.assertEqual(s.evaluate((0,30,0),trace=True)[2],
                         [dict(entry=34,update=91,clock=3003,B=96,raw=31693,metal=True)])
        self.assertEqual(s.evaluate((0,30,10))[0],0)

    def test_multiple_entries(self):
        s = Shrine(self.game,0x32741,interval(1,100))
        for script in ((0,30,0),(0,30,10),(3,18,8)):
            bits, _, events = s.evaluate(script,trace=True)
            self.assertEqual(len({e['entry'] for e in events}),len(events))
            for event in events:
                self.assertEqual(bool(bits & (1<<event['entry'])),event['raw']>=30721)


if __name__=='__main__':
    unittest.main()
