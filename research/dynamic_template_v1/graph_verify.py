"""Run the exact shared ONNX graph with independently sized runtime inputs."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib,json
import cv2 as cv
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import torch
from view_head import References, INPUTS, export_onnx,from_file,pack_patches
from score_dynamic import bank_get

def feed(rs,ids,queries):
    return (*rs.subset(np.asarray(ids)),*queries)

def inputs(v):
    return {k:x.detach().numpy() for k,x in zip(INPUTS,v)}

def make(assets,ids):
    p=[];sz=[];mid=[]
    for j in ids:
        em=assets['bgra'][j]
        x,y,w,h=cv.boundingRect(em[:,:,3].copy())
        color=(em[y:y+h,x:x+w,:3].astype(np.float32)*.72+33).clip(0,255).astype(np.uint8)
        p.append(cv.copyMakeBorder(color,max(1,h//8),max(1,h//8),max(1,w//8),max(1,w//8),cv.BORDER_REPLICATE))
        sz.append((max(w,5),max(h,5)))
        mid.append(56.+j%83)
    return pack_patches(p,sz,mid)

def run(a):
    if a.out.exists():raise FileExistsError(a.out)
    cv.setNumThreads(1);torch.set_num_threads(1)
    grown=bank_get(a.unseen_bank)
    rs=References(grown);head=from_file(a.weight_file)
    species=np.asarray(rs.species)
    unique=sorted(set(map(int,species)))
    if len(unique)<2:raise ValueError('needs two runtime classes for the substitution check')
    held=json.loads(a.weight_file.read_text())['withheld']
    if not set(unique)<=set(held):raise ValueError('runtime demonstration is not limited to withheld species')
    w=hashlib.sha256(a.weight_file.read_bytes()).hexdigest()
    j0=int(np.flatnonzero(species==unique[0])[12]);j1=int(np.flatnonzero(species==unique[1])[12])
    ref1=[j0,j0+2,j1];q1=[j1,j0+1,j0+3,j1+1]
    template_example=feed(rs,ref1,make(grown,q1))
    graph=export_onnx(head,a.out,template_example)
    checksum=hashlib.sha256(a.out.read_bytes()).hexdigest()
    ref=ReferenceEvaluator(graph)
    values=[];control={}
    for ids,qid in [(ref1,q1),([j1,j0],[j1]),([j0,j0+1,j0+2,j1,j1+1],[j1,j0,j0+2]),
                   ([j1,j0+2,j0],q1),([j0,j0+2,j0],q1)]:
        arr=feed(rs,ids,make(grown,qid))
        v=ref.run(None,inputs(arr))[0]
        with torch.no_grad():u=head(*arr).numpy()
        np.testing.assert_allclose(v,u,rtol=2e-4,atol=2e-4)
        values.append(v)
        control[str(len(control))]=dict(shape=list(v.shape),abs_error=float(np.max(np.abs(v-u))))
    if not np.allclose(values[0][[2,1,0]],values[3],atol=2e-5):
        raise ValueError('template row swap should swap output')
    if not np.allclose(values[0][0],values[4][2],atol=2e-5) or np.allclose(values[0][2],values[4][2],atol=2e-5):
        raise ValueError('replacing a supplied shape should change the compared row')
    if hashlib.sha256(a.out.read_bytes()).hexdigest()!=checksum:raise ValueError('model changed on runtime reference swap')
    # OpenCV backend compatibility is measured separately; failure does not
    # change the portable graph result checked by the ONNX reference runtime.
    try:
        cvdnn=cv.dnn.readNetFromONNX(str(a.out))
        for k,arr in inputs(template_example).items():cvdnn.setInput(arr,k)
        val=cvdnn.forward()
        np.testing.assert_allclose(val,values[0],rtol=2e-4,atol=2e-4)
        other=dict(passed=True)
    except Exception as e:
        other=dict(passed=False,kind=type(e).__name__,message=str(e).splitlines()[0][:420])
    return dict(weights_sha256=w,onnx_sha256=checksum,onnx_bytes=a.out.stat().st_size,
        initializers={t.name:list(t.dims)for t in graph.graph.initializer},
        runtime_only_species=unique,case=control,reference_row_permutation=True,
        different_shape_changes_score=True,template_replacement_changes_only_target_row=bool(np.allclose(values[0][:2],values[4][:2],atol=2e-5)),
        opencv_runtime_single_sample=other)
def cli():
    p=ArgumentParser(description=__doc__)
    for n in ('unseen_bank','weight_file','out'):p.add_argument(n,type=Path)
    print(json.dumps(run(p.parse_args()),indent=2))
if __name__=='__main__':cli()
