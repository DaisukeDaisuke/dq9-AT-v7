"""Measurement-only neutral DS follow-camera reference."""
import math
import numpy as np

S=31129/57344
C=(1.-S*S)**.5
D=14.
FY=96.*3959/1050
FX=128.*4096/5461*3959/1050
H=.75

def project(xz,theta=0.,dy=0.):
    c,s=math.cos(theta),math.sin(theta)
    a=np.asarray(xz)@np.array([[c,s],[-s,c]])
    x,z=a[...,0],a[...,1]
    depth=D-S*(dy-H)-C*z
    return np.stack((128.+FX*x/depth,96.+FY*(S*z-C*(dy-H))/depth),axis=-1)
