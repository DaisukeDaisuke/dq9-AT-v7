from unittest import TestCase
import cv2 as cv
import numpy as np

from engine_stream import reverse_fields,fit
from vision.clock import RenderClock,make_updates
from vision.maps import Reference,arrow


class TestStream(TestCase):
    def test_backward_must_keep_same_partition(self):
        a=dict(trace=[dict(partition=['a'],Y=3,Z_hex=hex(1<<20),path_index=1),
                      dict(partition=['b'],Y=2,Z_hex=hex(1<<21),path_index=2)])
        b=dict(trace=[dict(partition=['b'],Y=5,Z_hex=hex(1<<25),path_index=3)])
        cfg=dict(cut=2,end=2,later=dict(no_new=[0,0]))
        out=reverse_fields([a,b],[cfg,dict(cfg,gap=[1,2])],None)
        self.assertEqual(out[0]['backward']['entry'],[21])
        self.assertEqual(out[0]['backward']['surviving_paths'],1)
        self.assertEqual(out[1]['backward']['at'],[30])

    def test_fit_pts(self):
        scenario=dict(entry_offsets=[-.10,0,.10])
        packet=dict(first=4.2,last=19.35,key='F05',before=4.15,previous='M03')
        params,entry,x=fit(scenario,packet,19.6)
        self.assertEqual(params['starts'][0],params['min_start'])
        self.assertEqual(entry,[4.15,4.2])
        self.assertEqual(x,[19.35,19.6])

    def test_shifted_ref(self):
        rng=np.random.default_rng(27)
        field=rng.integers(0,256,(224,256,3),dtype=np.uint8)
        result=Reference(field[:,:,::-1]).register(cv.cvtColor(field[20:212],cv.COLOR_BGR2GRAY))
        self.assertEqual(result[1:],(0,20))
        small=field[30:100,70:130].copy()
        s=np.full((192,256,3),180,np.uint8);s[40:110,20:80]=small
        self.assertEqual(Reference(small[:,:,::-1]).register(cv.cvtColor(s,cv.COLOR_BGR2GRAY))[1:],(-20,-40))

    def test_arrow_not_fixed_origin(self):
        s=np.zeros((192,256,3),np.uint8)+45
        cv.arrowedLine(s,(111,115),(52,65),(245,166,13),3)
        v=arrow(s)
        self.assertIsNotNone(v)
        self.assertLess(v['direction'][0],-.6)
        self.assertLess(v['direction'][1],-.5)
        self.assertIsNone(arrow(np.full_like(s,[184,162,51])))

    def test_render_timers_are_hypotheses(self):
        a=make_updates([.033,.066,.116,.259],0.,.32,lead=0)
        b=make_updates([.033,.066,.116,.259],0.,.32,lead=1)
        self.assertEqual(a[2][1:],(50,3))
        self.assertEqual(b[2][1:],(33,2))
        self.assertTrue(all(x[0]<y[0] for x,y in zip(a,a[1:])))
        self.assertIsNone(RenderClock().sample(0.,np.zeros((192,256,3),np.uint8)))

class TestIdentification(TestCase):
    def test_conditional_endpoint_is_not_action_selection(self):
        from engine_stream import at_summary
        field=dict(map='F06',backward=dict(at=[73,73]))
        r=at_summary(field,{'end':41.667},[1,3])
        self.assertEqual(r['identified_at'],73)
        self.assertIsNone(r['identified_shrine_entry'])
        self.assertEqual(r['shrine_entry_interval'],[74,76])
        self.assertEqual(r['assurance'],'finite_conditional')
        self.assertNotIn('spawn',r)
        self.assertEqual(at_summary(field,{'end':41.667},[1,1])['identified_shrine_entry'],74)
        field['backward']['at']=[48,73]
        self.assertIsNone(at_summary(field,{'end':41.667})['identified_at'])

    def test_provisional_color_alone_not_mandatory(self):
        from engine_stream import observations
        r=dict(t=2,map=dict(xz=[]),hits=[dict(track=1,species=78,xywh=[0,0,10,20],
             score=.72,seen=4,appearance_path='pigment_only'),
             dict(track=2,species=79,xywh=[10,0,10,20],score=.87,seen=5,appearance_path='template')])
        spec=dict(cut=2,min_start=0)
        segment=dict(key='F05',rows=[r])
        answer=observations(segment,spec,3)
        self.assertEqual(answer['provisional_omitted'],1)
        self.assertEqual(answer['episodes'][0]['samples'][0]['boxes'],[[79]])
        self.assertEqual(observations(segment,dict(spec,allow_provisional=True),3)['provisional_omitted'],0)

    def test_marker_clock_one_pixel_bias_across_history(self):
        from walking import marker_clock_score
        from player.movement import State
        from resources import Q
        path=[State(i*Q,0,0,0) for i in range(1,4)]
        origin=dict(raw=(0,0,0))
        grid=[1,2,3]
        events=[(0,1,[1,0],[2,0]),(1,2,[2,0],[3,0]),(2,3,[3,0],[4,0])]
        self.assertEqual(marker_clock_score(path,grid,origin,events,4096,2,0,0), ([(1,0)],0))
        events[-1]=(2,3,[3,0],[9,0])
        self.assertEqual(marker_clock_score(path,grid,origin,events,4096,2,0,0), ([(1,0)],1))

    def test_bitset_rank_order(self):
        from constraints import members
        rng=np.random.default_rng(73)
        for maximum,n in [(99,11),(999,70),(10000,500),(30000,1500)]:
            values=sorted(int(i) for i in rng.choice(maximum,n,replace=False))
            self.assertEqual(list(members(sum(1<<i for i in values))),values)

    def test_reverse_fields_from_raw_masks_keeps_entry_relation(self):
        a=dict(trace=[dict(partition=['a'],Y=3,Z_raw=1<<20,path_index=1),
                      dict(partition=['a'],Y=2,Z_raw=1<<21,path_index=2)])
        b=dict(trace=[dict(partition=['a'],Y=5,Z_raw=1<<25,path_index=3)])
        cfg=dict(cut=2,end=2,later=dict(no_new=[0,0]))
        out=reverse_fields([a,b],[cfg,dict(cfg,gap=[1,2])],None)
        self.assertEqual(out[0]['backward']['entry'],[20,21])
        self.assertEqual(out[1]['backward']['at'],[30])


    def test_floor_does_not_raise_bounds_from_color_only(self):
        from floor_stream import Floor
        f=Floor(None,1,{'score_min':.65},40)
        a=dict(fresh=True,frames=[])
        f.observe(a,dict(t=1,hits=[dict(species=78,seen=3,score=.73,appearance_path='pigment_only')]))
        self.assertEqual(a['frames'],[])
        self.assertEqual(a['provisional_omitted'],1)
