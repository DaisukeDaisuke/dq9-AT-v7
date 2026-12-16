"""Closed-form removal of an affine luminance background per ROM silhouette.

The cropped data still have to show some of the object under the fog. This
operation cannot reconstruct any occluded pixel or infer a held game node.
"""
import numpy as np
import cv2 as cv
from vision.rom_match import SIDE,dot

class AffineLuma:
    def __init__(self,m):
        yy,xx=np.mgrid[:SIDE,:SIDE].astype(np.float32)
        self.design=np.stack([np.ones(SIDE*SIDE,np.float32),xx.ravel()/(SIDE-1)-.5,
                                                            yy.ravel()/(SIDE-1)-.5])
        self.m=m
        b=m.mask[:,None,:]*self.design[None]
        g=np.einsum('tin,jn->tij',b,self.design).astype(np.float32)
        self.ridge=np.linalg.inv(g+np.eye(3,dtype=np.float32)[None]*.0001)
        # m.texture is the centered ROM template premultiplied by its
        # normalized alpha weight. Its arbitrary luma scale cancels here.
        signal=np.divide(m.texture,m.mask,out=np.zeros_like(m.texture),where=m.mask>1e-8)
        c=np.einsum('tij,tj->ti',self.ridge,np.einsum('tin,tn->ti',b,signal))
        z=signal-c@self.design
        norm=np.sqrt(np.maximum((m.mask*z*z).sum(axis=1,keepdims=True),1e-6))
        self.weight=z*m.mask/norm
        self.project=b

    def scores(self,im,boxes,allowed):
        idx,score,detail=self.m.compare(im,boxes,allowed)
        tile=np.stack([cv.resize(im[y:y+h,x:x+w],(SIDE,SIDE),interpolation=cv.INTER_AREA).astype(np.float32)
                       for x,y,w,h in boxes]).reshape(len(boxes),-1,3)
        gray=(tile[:,:,0]+2*tile[:,:,1]+tile[:,:,2])*.25
        p=self.project[idx]
        gm=dot(p.reshape(len(idx)*3,-1),gray).reshape(len(idx),3,-1)
        residue=dot(self.m.mask[idx],gray**2)-np.einsum('tib,tij,tjb->tb',gm,self.ridge[idx],gm)
        texture=dot(self.weight[idx],gray)/np.sqrt(np.maximum(residue,0)+36)
        contrast=np.where(residue>=45,texture,0.)
        c0=detail[1]
        strength=np.where(self.m.small_gray[idx,None],.35,.32)
        new=np.where(score>0,np.minimum(score+(contrast-c0)*strength,1.),0.)
        return idx,new
