import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from view_head import References, Similarity,export_onnx,pack_patches,INPUTS
from learn_compare import irls
from onnx.reference import ReferenceEvaluator

def assets():
    y,x=np.mgrid[:34,:34]
    p=np.zeros((3,34,34,4),np.uint8)
    for i,mask in enumerate((((x-16)**2+(y-16)**2)<120, (abs(x-16)+abs(y-16))<15, ((x-12)**2/180+(y-18)**2/90)<1)):
        p[i,:,:,:3]=np.stack([x*5,y*5,(x+y)*3],axis=-1)
        p[i,:,:,3]=mask.astype(np.uint8)*255
    return dict(views=['1_p0','2_p0','9_p0'],bounds=[[0,0,12,12],[0,0,11,15],[0,0,17,11]],bgra=p)

class DynamicTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_solve(self):
        a=np.array([[2.,1.],[3.,1.],[-2.,1.],[-3.,1.]])
        y=np.array([1.,1.,0.,0.]);w=np.ones(4)
        coeff,d=irls(a,y,w,[0.,0.],[0.,0.],[.01,.01])
        self.assertLess(d['end_loss'],d['start_loss'])
        self.assertGreater(coeff[0],.1)
    def test_independent_query_counts(self):
        bank=assets();templates=References(bank)
        q=pack_patches(bank['bgra'][[0,2],:,:,:3],[[22,22],[24,15]],[34.,75.])
        q1=pack_patches(bank['bgra'][[2],:,:,:3],[[24,15]],[75.])
        net=Similarity()
        with tempfile.TemporaryDirectory()as d:
            ref0=templates.subset(np.array([0,1]));ref1=templates.subset(np.array([2,0,1]))
            graph=export_onnx(net,Path(d)/'test.onnx',(*ref0,*q))
            check=ReferenceEvaluator(graph)
            arr=(*ref1,*q1)
            out=check.run(None,{k:v.numpy()for k,v in zip(INPUTS,arr)})[0]
            self.assertEqual(out.shape,(3,1))
            np.testing.assert_allclose(out,net(*arr).numpy(),atol=2e-4,rtol=2e-4)
            self.assertGreater(float(np.max(np.abs(out[0]-out[1]))),1e-4)
if __name__=='__main__':unittest.main()
