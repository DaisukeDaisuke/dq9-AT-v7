"""Local silhouette descriptors generated from the ROM's saturated surfaces.

Unlike the box descriptor, an accessory outside the pigment can be absent.
Keep an independent whole-model match downstream when ambiguity is high.
"""
from collections import defaultdict
import cv2 as cv
import numpy as np

SIDE=12


def axes(im):
    # Positive only if the marked channel(s) beat BOTH alternative channels.
    # Includes red, green, blue, gold, purple and cyan. sRGB intensity varies
    # strongly with lighting; channel order is the more stable cue.
    b,g,r=[v.astype(np.int16) for v in cv.split(im[:,:,:3])]
    return [np.minimum(b-r,b-g),np.minimum(g-b,g-r),np.minimum(r-b,r-g),
            np.minimum(r-b,g-b),np.minimum(b-g,r-g),np.minimum(g-r,b-r)]


def registry(im,inside):
    for k,plane in enumerate(axes(im)):
        positive=(plane>22)&inside
        if positive.sum()<max(14,.11*inside.sum()):continue
        # Extract only the dominant body pigment. Another hue patch on the
        # same creature can corroborate the whole ROM-template score.
        ys,xs=np.where(positive)
        x0,y0,x1,y1=xs.min(),ys.min(),xs.max()+1,ys.max()+1
        if min(x1-x0,y1-y0)<3:continue
        yield k,(x0,y0,x1-x0,y1-y0),positive


def feature(mask):
    x=cv.resize(mask.astype(np.float32),(SIDE,SIDE),interpolation=cv.INTER_AREA)
    return x.ravel()/max(.001,np.linalg.norm(x))


class Matcher:
    def __init__(self,bank):
        blocks=defaultdict(list)
        for i,(key,im) in enumerate(zip(bank['views'],bank['bgra'])):
            sp,pose,yaw,_=key.split('_')
            if int(yaw)%60 or pose not in ('stand0','stand4','run0','run4'):
                continue
            fg=im[:,:,3]>135
            x,y,w,h=cv.boundingRect(fg.astype(np.uint8))
            for ax,(u,v,d,e),m in registry(im,fg):
                bits=feature(m[v:v+e,u:u+d])
                crop=(float((x-u)/d),float((y-v)/e),w/d,h/e)
                size=(float(bank['bounds'][i,2]*d/w),float(bank['bounds'][i,3]*e/h))
                chroma=axes(im)[ax][m]
                coverage=float(np.count_nonzero(m)/np.count_nonzero(fg))
                pigment=np.quantile(chroma,[.25,.50]).tolist()
                blocks[ax].append((int(sp),bits,d/e,crop,size,key,coverage,pigment))
        self.templates={}
        for ax,items in blocks.items():
            species,features,aspect,crop,size,views,coverage,color=zip(*items)
            self.templates[ax]=(np.array(species),np.stack(features),np.array(aspect),crop,np.array(size),views,
                                np.array(coverage),np.array(color))

    def scan(self,img,allowed,threshold=.65):
        out=[]
        for ax,plane in enumerate(axes(img)):
            if ax not in self.templates:continue
            sp,shapes,aspects,crops,sizes,views,coverage,colors=self.templates[ax]
            valid=np.isin(sp,list(allowed))
            features=shapes[valid]
            if not len(features):continue
            indices=np.flatnonzero(valid)
            for limit in (18,30,49):
                mask=(plane>limit).astype(np.uint8)
                _,labels,stats,_=cv.connectedComponentsWithStats(mask)
                for i,(x,y,w,h,n) in enumerate(stats[1:],1):
                    if not (3<=min(w,h) and w*h<=2800 and n>=10 and n>=.22*w*h):
                        continue
                    if x>=210 and y<35:
                        continue
                    f=feature(labels[y:y+h,x:x+w]==i)
                    angle=np.log(w/h/aspects[valid])
                    ratio=(np.log(w/sizes[valid,0])+np.log(h/sizes[valid,1]))*.5
                    expected=np.log(1.08+.005*(y+h/2))
                    kind=features@f-.40*angle**2-.30*(ratio-expected)**2
                    k=int(kind.argmax())
                    j=indices[k];score=float(kind[k])
                    if score<threshold:continue
                    competitor=kind[sp[valid]!=sp[j]].max(initial=0.)
                    if score-competitor<.025:continue
                    u,v,d,e=crops[j]
                    l=max(2,int(x+u*w));t=max(2,int(y+v*h))
                    r=min(254,int(x+(u+d)*w+1));b=min(190,int(y+(v+e)*h+1))
                    if min(r-l,b-t)<6:continue
                    observed=plane[y:y+h,x:x+w][labels[y:y+h,x:x+w]==i]
                    strength=float(np.quantile(observed,.25)/max(1.,colors[j,0]))
                    # Morphology does not disambiguate a gold/cyan terrain
                    # edge. Require local pigment to be isolated from
                    # pixels *outside* the candidate block.
                    ll,tt=max(0,x-4),max(0,y-4)
                    rr,bb=min(plane.shape[1],x+w+4),min(plane.shape[0],y+h+4)
                    panel=plane[tt:bb,ll:rr]>limit
                    collar=panel.sum()-panel[y-tt:y-tt+h,x-ll:x-ll+w].sum()
                    ring=panel.size-w*h
                    core=(collar<=.27*ring and coverage[j]>=.66 and strength>=.58 and score>=.925 and
                          score-competitor>=.055 and min(w,h)>=6 and n>=35)
                    out.append(dict(species=int(sp[j]),score=round(score,4),core=bool(core),
                                    chroma=round(strength,4),coverage=round(float(coverage[j]),4),
                                    margin=round(float(score-competitor),4),
                                    collar=round(float(collar/max(1,ring)),4),
                                    xywh=(l,t,r-l,b-t),foot=[(l+r)//2,b],view=views[j],
                                    source='pigment'))
        dedup=[]
        for q in sorted(out,key=lambda q:-q['score']):
            if any(abs(q['foot'][0]-d['foot'][0])<5 and abs(q['foot'][1]-d['foot'][1])<5 and
                   q['species']==d['species'] for d in dedup):continue
            dedup.append(q)
        return dedup
