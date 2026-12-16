"""Fit an uncertain planar inverse camera from static scene tracks and map motion.

A similar-looking creature is not evidence for a camera. Fit terrain flows
without species or RNG labels. Holds only on the same local floor/camera.
"""
from dataclasses import dataclass
import numpy as np
import cv2 as cv


@dataclass(frozen=True)
class Match:
    a: tuple
    b: tuple
    dx: float
    dz: float


def links(a,b,delta,max_features=100):
    """A->B, exclude HUD/party/upper decorative area, forward-back consistency."""
    mask=np.zeros(a.shape,np.uint8)
    mask[23:175,10:246]=255
    mask[72:132,91:160]=0
    mask[:43,209:]=0
    q=cv.goodFeaturesToTrack(a,max_features,.012,9,mask=mask)
    if q is None:return []
    p,flags,_=cv.calcOpticalFlowPyrLK(a,b,q,None,winSize=(19,19),maxLevel=2)
    if p is None:return []
    back,valid,_=cv.calcOpticalFlowPyrLK(b,a,p,None,winSize=(19,19),maxLevel=2)
    if back is None:return []
    fine=(flags.ravel()!=0)&(valid.ravel()!=0)&(np.linalg.norm(back-q,axis=2).ravel()<.9)
    q,p=q[fine,0],p[fine,0]
    keep=(p[:,0]>=4)&(p[:,0]<252)&(p[:,1]>=16)&(p[:,1]<181)
    return [Match(x.tolist(),y.tolist(),*delta) for x,y in zip(q[keep],p[keep])]


def unproject(xy,tilt,anchor):
    # Z = dy / ((1-lambda dy) * ppu_z), similarly X.
    p=np.asarray(xy,float)-np.asarray(anchor,float)
    denom=1.-tilt*p[...,1:2]
    if np.any(denom<=.25):
        raise ValueError("projection singular in screen domain")
    return p/denom


def fit(matches,tilts,anchor=(128,103),minimum=1.):
    if len(matches)<30:raise ValueError('too few terrain tracks')
    a=np.array([s.a for s in matches]);b=np.array([s.b for s in matches])
    want=np.array([(s.dx,s.dz) for s in matches])
    for tilt in tilts:
        diff=unproject(a,tilt,anchor)-unproject(b,tilt,anchor)
        delta=np.empty(2)
        for j in range(2):
            x=want[:,j]
            valid=np.abs(x)>minimum
            if valid.sum()<20:
                delta[j]=np.nan
            else:
                delta[j]=np.median(diff[valid,j]/x[valid])
        if not np.all(np.isfinite(delta)) or min(delta)<=0:
            continue
        residual=np.linalg.norm(diff/delta-want,axis=1)
        axis=np.abs(want)>minimum
        errors=np.abs(diff/delta-want)
        yield dict(tilt=float(tilt),x_ppu=float(delta[0]),z_ppu=float(delta[1]),
                   residual=np.quantile(residual,[.25,.5,.8,.95]).tolist(),tracks=len(a),
                   axis_error=[np.quantile(errors[axis[:,i],i],[.5,.8,.95]).tolist()for i in range(2)])
