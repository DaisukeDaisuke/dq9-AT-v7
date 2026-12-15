import os
import unittest

from pickup import Sweep, first_pass, metadata


class TestSweep(unittest.TestCase):
    def test_first(self):
        # A full site stops, an underfilled site has to draw twice again.
        self.assertEqual(first_pass({1:(30,1,4),2:(30,1,4)},[0,4,0,1,2],0,{}),(4,(2,)))
        self.assertEqual(first_pass({1:(30,1,4)},[0,4,0,1],0,{'1':1}),(3,(1,)))

    def test_roll_and_order(self):
        p=object.__new__(Sweep)
        p.free=(15,16,20)
        out,events=p.advance((30,15,0.),(33,34))
        self.assertEqual(events,((1,15),(2,16)))
        self.assertEqual(out[:2],(30,17))
        out,events=p.advance(out,(33,)*83)
        self.assertEqual(out[:2],(31,0))
        self.assertEqual(events,((4,20),))
        self.assertEqual(p.advance(out,(33,)*100)[1],())

    def test_threshold(self):
        p=object.__new__(Sweep)
        p.free=(1,)
        # Reset followed by one call for slot 1; no batch of 100 slots.
        out,events=p.advance((30,0,59.95),(33,34,33))
        self.assertEqual(events,((3,1),))
        self.assertEqual(out[:2],(30,2))
        with self.assertRaises(ValueError):
            p.advance((60,0,60.),(0,))

    @unittest.skipUnless(os.getenv('ROM'),'specify ROM')
    def test_data(self):
        data=metadata(os.environ['ROM'])
        self.assertEqual([a[6] for a in data[:2]],[(360,1,3),(60,3,4)])
        self.assertEqual(data[3][1],(30,1,4))
        cfg=dict(no_harvest=True,special_off=True,spring_draw=1,first_at=1,
                 visit=30,next_site=0,elapsed_s=59)
        p=Sweep(os.environ['ROM'],0x32741,cfg,20000)
        self.assertEqual((p.spring,p.end,len(p.free)),(3,175,26))
        self.assertEqual(p.minimum,175)
        cfg['next_site']=4
        self.assertEqual(Sweep(os.environ['ROM'],0x32741,cfg,20000).minimum,179)
        cfg.update(spring=5)
        with self.assertRaises(ValueError):
            Sweep(os.environ['ROM'],0x32741,cfg,20000)
