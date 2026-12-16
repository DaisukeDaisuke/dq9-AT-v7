"""Shared DQIX template comparator with dynamic reference/observation axes.

ROM assets, class labels and shape descriptors are runtime inputs, not model
initializers. A local caller supplies a model render bank and crop descriptors.
This module compares those descriptors; it is not a monster detector by itself.
"""
from dataclasses import dataclass
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from torch import nn

SIDE=20
P=SIDE*SIDE
PAD=2
C=3
NAMES=("affine_luma","luma","opp_b","opp_r","attenuated_chroma",
       "orientation","local_best_two","local_mean","size_fit","aspect_fit","enough_luma","matte_contrast")
INPUTS=("reference_signal","reference_mask","reference_orientation","reference_wh",
        "reference_plane_inverse","query_signal","query_orientation","query_wh","query_scale")
yy,xx=np.mgrid[:SIDE,:SIDE].astype(np.float32)
XY=np.stack([np.ones(P,np.float32),xx.ravel()/(SIDE-1)-.5,yy.ravel()/(SIDE-1)-.5])
PART=np.stack([((xx<SIDE/2)==u)&((yy<SIDE/2)==v) for u,v in ((0,0),(0,1),(1,0),(1,1))]).reshape(4,P).astype(np.float32)
def f32(x):return np.ascontiguousarray(x,dtype=np.float32)
def t32(x):return torch.from_numpy(f32(x))

def signal(tile):
    b,g,r=cv.split(f32(tile)/255)
    l=(b+2*g+r)*.25
    x=cv.Sobel(l,cv.CV_32F,1,0,scale=.25)
    y=cv.Sobel(l,cv.CV_32F,0,1,scale=.25)
    e=np.sqrt(x*x+y*y+.0001)
    orientation=np.stack([cv.GaussianBlur((o/e)**4*np.minimum(e,.53),(3,3),.65)
                          for o in (x,y,(x+y)*.70710678,(x-y)*.70710678)])
    d=orientation.ravel()
    return np.stack([l,b-g,r-g]).reshape(C,P),d/(max(np.linalg.norm(d),.05))

class References:
    def __init__(self,assets):
        self.keys=tuple(str(s)for s in assets['views'])
        self.species=np.array([int(s.partition('_')[0]) for s in self.keys],dtype=int)
        self.bounds=f32(assets['bounds'])[:,2:]
        v=[];w=[];o=[]
        for i,image in enumerate(assets['bgra']):
            alpha=image[...,3]
            x,y,wi,he=cv.boundingRect(alpha.copy())
            if wi<2 or he<2:raise ValueError(('empty template',self.keys[i]))
            rgb=image[y:y+he,x:x+wi,:3].astype(np.float32)
            a=f32(alpha[y:y+he,x:x+wi])/255
            dst=(SIDE-2*PAD,)*2
            mask=cv.resize(a,dst,interpolation=cv.INTER_AREA)
            color=cv.resize(rgb*a[...,None],dst,interpolation=cv.INTER_AREA)
            mask=np.pad(mask,PAD)
            # Neutral fill affects contour features only; colour and texture
            # moments below are computed with dynamic weighted mask.
            tile=np.pad(color,((PAD,PAD),(PAD,PAD),(0,0)))+(1-mask[...,None])*100
            rgb,d=signal(tile)
            v.append(rgb);o.append(d);w.append(mask.ravel()/max(mask.sum(),1e-6))
        m=f32(w)
        g=np.einsum('tp,ip,jp->tij',m,XY,XY)+np.eye(3,dtype=np.float32)[None]*1e-4
        self.all=(f32(v),m,f32(o),self.bounds,np.linalg.inv(g))
    def subset(self,indices):
        return tuple(t32(x[indices]) for x in self.all)
    def selected(self,allowed,cap):
        ids=[]
        for sid in sorted(allowed):
            ix=np.flatnonzero(self.species==sid)
            if len(ix)>cap:
                # Keep poses and viewing angles spread through the ordered bank.
                ix=ix[(np.arange(cap)*len(ix)//cap).astype(int)]
            ids.extend(ix.tolist())
        if not ids:raise ValueError('no dynamic references selected')
        return np.asarray(ids,dtype=int)

def pack_patches(patches,wh,center_y):
    v=[];o=[]
    for p in patches:
        if p.ndim!=3 or p.shape[2]!=3 or min(p.shape[:2])<3:raise ValueError('bad image patch')
        r,e=signal(cv.resize(p,(SIDE,SIDE),interpolation=cv.INTER_AREA))
        v.append(r);o.append(e)
    return t32(v),t32(o),t32(wh),t32(1.08+.005*np.asarray(center_y,dtype=np.float32)) 

def box_patch(screen,box):
    x,y,w,h=map(int,box)
    px=max(1,round(w*PAD/(SIDE-2*PAD)));py=max(1,round(h*PAD/(SIDE-2*PAD)))
    if min(w,h)<3 or not 0<=x<=x+w<=screen.shape[1] or not 0<=y<=y+h<=screen.shape[0]:
        raise ValueError(('bounds',box,screen.shape))
    x0=max(0,x-px);y0=max(0,y-py);x1=min(screen.shape[1],x+w+px);y1=min(screen.shape[0],y+h+py)
    p=screen[y0:y1,x0:x1]
    return cv.copyMakeBorder(p,y0-(y-py),y+h+py-y1,x0-(x-px),x+w+px-x1,cv.BORDER_REPLICATE)

def screen_inputs(screen,boxes):
    return pack_patches([box_patch(screen,b)for b in boxes],[b[2:]for b in boxes],[b[1]+b[3]/2 for b in boxes])

def sq(x):return x*x
def clip(x,l=0.,h=1.):return torch.clamp(x,min=l,max=h)

class Similarity(nn.Module):
    def __init__(self,weights=None,bias=0.):
        super().__init__()
        w=PRIOR if weights is None else weights
        self.register_buffer('coefficients',t32(w))
        self.register_buffer('intercept',t32(float(bias)))
        self.register_buffer('xy',t32(XY))
        self.register_buffer('parts',t32(PART))
    def features(self,ref,m,e,wh,inv,q,qe,qwh,qs):
        # Moments by MatMul; same dynamic template support for every feature.
        # No giant [template, crop, pixel] array.
        t=ref.transpose(0,1)
        qc=q.transpose(0,1)
        mu=(t*m).sum(dim=-1,keepdim=True)
        cen=t-mu
        vx=(sq(cen)*m).sum(dim=-1,keepdim=True)
        qm=m@qc.transpose(1,2)
        vy=torch.clamp((m@sq(qc).transpose(1,2))-sq(qm),min=0.)
        cov=(cen*m)@qc.transpose(1,2)
        ncc=cov/torch.sqrt((vx+.0002)*(vy+.0007))
        chroma_cov=cov[1]+cov[2]
        energy=vx[1]+vx[2]
        gain=clip(chroma_cov/(energy+.0009),.28,1.25)
        pigment=torch.exp(-torch.clamp(vy[1]+vy[2]+gain*(gain*energy-2*chroma_cov),min=0.)/.024)
        # Weighted projection out of [constant,x,y]. Positive broad slopes from
        # fog or where a crop straddles a wall are not a body by themselves.
        l=t[0];q0=qc[0]
        u=m.unsqueeze(1)*self.xy
        p=u@q0.T
        target=inv@(u@l.unsqueeze(-1))
        residual=l-(target.transpose(1,2)@self.xy).squeeze(1)
        template=(residual*m)/torch.sqrt((sq(residual)*m).sum(dim=1,keepdim=True)+.00015)
        qvar=torch.clamp(m@sq(q0).T-(p*(inv@p)).sum(dim=1),min=0.)
        affine=(template@q0.T)/torch.sqrt(qvar+.0006)
        # Four purely geometrical regions. At most two strong parts can vote
        # for an occluded template. Global features still veto accidental fit.
        part=self.parts.unsqueeze(1)*m
        mass=part.sum(dim=-1,keepdim=True)
        part=part/(mass+1e-6)
        lc=l-(part*l).sum(dim=-1,keepdim=True)
        cn=(lc*part)@q0.T
        vv=torch.clamp(part@sq(q0).T-sq(part@q0.T),min=0.)
        nc=cn/torch.sqrt(((sq(lc)*part).sum(dim=-1,keepdim=True)+.0003)*(vv+.0009))
        ok=(mass>.07).float()
        local_av=(nc*ok).sum(dim=0)/(ok.sum(dim=0)+1e-4)
        local_best=torch.topk(nc*ok-.9*(1.-ok),2,dim=0).values.mean(dim=0)
        edge=e@qe.T
        ratio=torch.log(qwh.T.unsqueeze(1)/wh.T.unsqueeze(-1))
        sized=clip(sq(.5*(ratio[0]+ratio[1])-torch.log(qs)),0.,3.)
        aspect=clip(sq(ratio[0]-ratio[1]),0.,3.)
        enough=clip(torch.sqrt(vy[0]+1e-7)/.18)
        # Outside region compensates for a flat window crossing coloured fog.
        # This is a contrast cue, neither a segmentation nor absence evidence.
        matte=(m>1e-6).float()
        out=1.-matte
        out=out/(out.sum(dim=-1,keepdim=True)+1e-6)
        contrast=clip(torch.abs(qm[0]-out@q0.T)/.30)
        return torch.stack((affine,ncc[0],ncc[1],ncc[2],pigment,edge,local_best,local_av,
                           -sized,-aspect,enough,contrast),dim=-1)
    def forward(self,*args):
        return self.features(*args)@self.coefficients+self.intercept

PRIOR=f32([1.12,.28,.21,.21,.78,1.22,.26,.19,.76,.6,.56,.15])
def from_file(json_weights):
    import json
    d=json.loads(Path(json_weights).read_text())
    if tuple(d['feature_names'])!=NAMES:raise ValueError('feature contract mismatch')
    return Similarity(d['coefficients'],d['intercept'])

def export_onnx(model,path,args):
    """No captured bank tensors become initializers; inputs may change shape."""
    import onnx
    torch.onnx.export(model,tuple(args),str(path),input_names=list(INPUTS),output_names=['score'],
                     dynamo=False,opset_version=17,
                     dynamic_axes={**{s:{0:'template_count'}for s in INPUTS[:5]},
                                   **{s:{0:'query_count'}for s in INPUTS[5:]},
                                   'score':{0:'template_count',1:'query_count'}})
    graph=onnx.load(str(path))
    onnx.checker.check_model(graph)
    generic=[model.coefficients.numpy(),model.intercept.numpy(),XY,PART,PART[:,None]]
    g=[onnx.numpy_helper.to_array(t)for t in graph.graph.initializer]
    ban=[(t.name,tuple(t.dims))for t,v in zip(graph.graph.initializer,g) if
         not any(w.shape==v.shape and np.array_equal(v,w)for w in generic)]
    if ban:raise ValueError(('possibly baked template',ban))
    if tuple(t.name for t in graph.graph.input)!=INPUTS:raise ValueError('graph dropped a dynamic argument')
    return graph
