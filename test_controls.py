import unittest
import random
from controls import all_offsets, reverse, select
from constraints import interval


class TestControls(unittest.TestCase):
    def test_forward_backward(self):
        rng=random.Random(14)
        for _ in range(90):
            b=rng.getrandbits(65)
            lo=rng.randrange(6)
            hi=lo+rng.randrange(18)
            must=maybe=b>>lo
            for d in range(lo+1,hi+1):
                must &= b>>d
                maybe |= b>>d
            self.assertEqual(all_offsets(b,lo,hi),must)
            self.assertEqual(reverse(b,lo,hi),maybe)

    def test_group_history(self):
        class Toy:
            entries=interval(1,5)
            def evaluate(self,cmd,timing=None,phase=0):
                # A different timing profile fails on entry 4.
                a=interval(1,5) if phase==0 else interval(1,3)|(1<<5)
                if cmd[0]:
                    a=interval(2,5)
                timing[3000]=a & interval(1,4)
                timing[3300]=a & (1<<5)
                return a,3300,None
        report=select(Toy(),interval(0,2),[1,3],[{},dict(phase=1)],[(0,1,0),(1,1,0)])
        self.assertFalse(report['common'])
        self.assertNotIn('recommended',report)
        self.assertEqual(report['best_support'],2)
        self.assertEqual(report['covered_parents'],3)
        self.assertEqual(report['best_subset'],[1,2])
        self.assertEqual(report['subset_clock_ms'],3300)
