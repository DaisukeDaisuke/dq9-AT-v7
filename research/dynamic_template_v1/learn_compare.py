"""Deterministic shared-weight fitting with whole-episode isolation.

Regenerate *locally*: the dataset, parameters, NSBMD/NSBTX, rendered crops and
raw frame outputs stay private. The code is independent of the model files.
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import dataclass
import hashlib,json,math
from time import perf_counter
import cv2 as cv
import numpy as np
import torch

from resources import Game
from pair_tags import samples,candidates
from view_head import NAMES,PRIOR,References,Similarity,box_patch,pack_patches,screen_inputs,f32
from vision.rom_match import proposals,command_overlay,overlaps_overlay

MAP={20005:'F05',20006:'F06',7402:'D04M02'}
def allowed_map(game,k):
    return {s for g in game.groups(k)for s,w in g['entries']if w}
def core_box(wh,limit=(256,192)):
    x0,y0,x1,y1=map(int,wh)
    if min(x1-x0,y1-y0)<5 or max(x1-x0,y1-y0)>83:return None
    if not 2<=x0<x1<=limit[0]-2 or not 4<=y0<y1<=limit[1]-2:return None
    return x0,y0,x1-x0,y1-y0
def is_near(b,actor,pad):
    x,y,w,h=b
    u,v=actor['root']
    return x-pad<=u<=x+w+pad and y-pad<=v<=y+h+pad+7

def fog(p,rng,clean_screen):
    h,w=p.shape[:2]
    yy,xx=np.mgrid[:h,:w].astype(np.float32)
    alpha=float(rng.uniform(.48,.95))
    veil=np.array(rng.uniform(55,162,3),np.float32)
    color=p.astype(np.float32)*alpha+(1-alpha)*(veil+35*(xx[...,None]/max(1,w-1)-.5)
                                                   +15*(yy[...,None]/max(1,h-1)-.5))
    if rng.random()<.52:
        n=int(rng.integers(max(3,w//5),max(4,2*w//5)))
        x=int(rng.integers(0,max(1,w-n+1)))
        yy0=int(rng.integers(max(1,h//3)))
        yy1=min(h,yy0+max(2,h*2//3))
        u=int(rng.integers(max(1,clean_screen.shape[1]-n)))
        v=int(rng.integers(max(1,clean_screen.shape[0]-(yy1-yy0))))
        color[yy0:yy1,x:x+n]=clean_screen[v:v+yy1-yy0,u:u+n]*.82+.18*color[yy0:yy1,x:x+n]
    if rng.random()<.38:color=cv.GaussianBlur(color,(3,3),.65)
    return np.clip(color,0,255).astype(np.uint8)

@dataclass
class Cases:
    names:list
    labels:list
    maps:dict
    features:dict
    species:dict
    mode:list

def build(a,episode_paths,hard_exclude,cap,extra_noise,keep_frame_holds=False):
    with np.load(a.bank,allow_pickle=False)as b:
        ix=np.array([int(s.split('_')[0])not in hard_exclude for s in b['views']])
        rt=References({k:b[k][ix]for k in ('views','bounds','bgra')})
    g=Game(a.rom)
    ref={};train_allowed={}
    for k in MAP.values():
        ids=rt.selected(allowed_map(g,k)-hard_exclude,cap)
        ref[k]=(rt.subset(ids),rt.species[ids])
        train_allowed[k]=set(ref[k][1])
    net=Similarity()
    fr=defaultdict(list);sp={};names=[];js=[];modes=[];maps=defaultdict(list)
    rng=np.random.default_rng(a.seed)
    case_count=Counter()
    for ep in episode_paths:
        folder=a.corpus/ep
        if not folder.is_dir():raise ValueError(('no such corpus episode',ep))
        for img,mask,tag in samples(folder,a.lag):
            if not tag['reliable']:continue
            k=MAP[tag['raw']['map']]
            if keep_frame_holds and any(w['species']in hard_exclude for w in tag['raw']['slots']):
                case_count['episodes_with_heldout_species_ignored']+=1
                continue
            im=img[192:];hud=command_overlay(im);all_actors=candidates(tag['raw'])
            positives=[]
            for o in tag['actors']:
                if o['inspect'] or o['species']not in train_allowed[k]:continue
                b=core_box(o['body_bbox'])
                if b is None or overlaps_overlay(b,hud):continue
                positives.append((b,o['species'],'plain'))
            # Don't let adjacent video frames completely dominate the solve.
            height=tag['frame']//4
            if height%2:continue
            if not positives and height%4:continue
            neg=[]
            for b in proposals(im):
                x,y,w,h=b
                if min(w,h)<6 or max(w,h)>69 or overlaps_overlay(b,hud):continue
                if mask[y:y+h,x:x+w].sum()>5 or any(is_near(b,o,16)for o in all_actors):continue
                neg.append(b)
            neg.sort()
            if len(neg)>3:neg=[neg[j]for j in rng.choice(len(neg),3,replace=False)]
            if len(neg)<2:
                w,h=positives[0][0][2:] if positives else [18,22]
                for _ in range(14):
                    x,y=int(rng.integers(10,246-w)),int(rng.integers(24,183-h))
                    b=x,y,w,h
                    if not overlaps_overlay(b,hud) and not mask[y:y+h,x:x+w].any() and not any(is_near(b,o,20)for o in all_actors):
                        neg.append(b)
                    if len(neg)>=2:break
            crops=[]
            for b,s,t in positives+[(b,-1,'background')for b in neg]:
                p=box_patch(im,b);crops.append((p,b,s,t))
                if s>0 and extra_noise:crops.append((fog(p,rng,im),b,s,'occlusion_veil'))
            if not crops:continue
            dp=pack_patches([q[0]for q in crops],[q[1][2:]for q in crops],[q[1][1]+q[1][3]/2 for q in crops])
            rt0,sids=ref[k]
            with torch.no_grad():f=net.features(*rt0,*dp).numpy()
            sp[k]=sids
            for j,(_,b,s,t) in enumerate(crops):
                fr[k].append(f[:,j,:]);maps[k].append(len(names))
                names.append((ep,tag['frame']));js.append(s);modes.append(t)
                case_count[t]+=1
    obj=Cases(names,js,{k:np.asarray(v)for k,v in maps.items()},
          {k:np.stack(v)for k,v in fr.items()},sp,modes)
    return obj,dict(case_count)

def groups(d):
    for k,idx in d.maps.items():
        species=d.species[k]
        for i,f in zip(idx,d.features[k]):
            yield int(i),species,f,d.labels[i]

def derive(d,w,b,challenges=5,add_pair=True):
    r=[];y=[];v=[];strong=Counter()
    for i,s,f,truth in groups(d):
        z=f@w+b
        ns=np.flatnonzero(s!=truth);ps=np.flatnonzero(s==truth)
        if len(ns):
            # Different wrong species are useful even if one has many views.
            ix=[j[np.argmax(z[j])]for sid in np.unique(s[ns]) if len(j:=np.flatnonzero(s==sid))]
            neg=sorted(ix,key=lambda j:-z[j])[:challenges]
            r.extend(f[neg]);y.extend([0.]*len(neg))
            v.extend([(.7 if truth>0 else .6)/len(neg)]*len(neg))
        if not len(ps):continue
        pos=ps[np.argsort(-z[ps],kind='stable')[:2]]
        r.extend(f[pos]);y.extend([1.]*len(pos));v.extend([1./len(pos)]*len(pos))
        if add_pair and len(ns):
            # Do not learn a class-index lookup; compare feature differences
            # between the best plausible positive and each hard alternative.
            for n in neg:
                r.append(np.r_[f[pos].mean(axis=0)-f[n]]) 
                y.append(1.);v.append(.8/len(neg));strong['pair']+=1
        strong[d.mode[i]]+=1
    r=np.stack(r).astype(np.float64)
    design=np.c_[r,np.ones(len(r))]
    if add_pair:
        # Pair ranking is invariant to the intercept. The group order above
        # makes pair rows identifiable without floating-point heuristics.
        q=0
        for _,s,_,truth in groups(d):
            nn=min(challenges,len(set(s)-{truth}));pp=min(2,int(np.sum(s==truth)))
            q+=nn+pp
            if pp and nn:design[q:q+nn,-1]=0.;q+=nn
        if q!=len(r):raise AssertionError('contrast index mismatch')
    return design,np.array(y),np.array(v),dict(strong)

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-35,35)))

def irls(X,y,importance,initial,target,lam):
    """Weighted logistic Newton solve, ridge to a shape-free analytic prior.

    Hessian = X^T diag(w p(1-p)) X + Lambda; solve with exact linear algebra
    for 13 unknowns, not a black-box classifier or class-specific kernels.
    """
    p0=np.array(target,dtype=np.float64)
    w=np.array(initial,dtype=np.float64)
    ridge=np.asarray(lam,dtype=np.float64)
    importance=importance/importance.sum()
    def loss(q):
        z=X@q
        return float((importance*(np.logaddexp(0.,z)-z*y)).sum()+.5*np.dot(ridge,(q-p0)**2))
    start=loss(w)
    it=0
    for it in range(1,40):
        p=sigmoid(X@w)
        gradient=X.T@(importance*(p-y))+ridge*(w-p0)
        curvature=X.T@((importance*p*(1-p))[:,None]*X)+np.diag(ridge)
        step=np.linalg.solve(curvature,gradient)
        if np.linalg.norm(step)<1e-7:break
        old=loss(w)
        for j in range(16):
            cand=w-(2.**-j)*step
            if loss(cand)<old:
                w=cand;break
        else:break
    return w,dict(start_loss=start,end_loss=loss(w),iterations=it,design_rows=len(X),
                  condition=float(np.linalg.cond(curvature)))

def scores(d,w,b):
    labels=[];ns=[];runner=[];z=[]
    for i,s,f,truth in groups(d):
        # Margins compare different species, not adjacent pose images.
        v=f@w+b;j=int(np.argmax(v));a=int(s[j])
        labels.append(truth);ns.append(a);z.append(float(v[j]))
        runner.append(float(v[j]-v[s!=a].max(initial=-35.)))
    return np.asarray(labels),np.asarray(ns),np.asarray(z),np.asarray(runner)

def calibrate(d,w,b):
    a,p,z,m=scores(d,w,b)
    # Calibration episodes are never optimized. Costs quoted are opportunities
    # for the tri-state readout (accepted class / unknown / no proposed body).
    ranking=[]
    for th in np.unique(np.r_[np.quantile(z,np.linspace(.20,.995,82)),max(z)+.01]):
        for gap in [0,.02,.04,.06,.10,.16,.22,.33,.48]:
            use=(z>=th)&(m>=gap)
            good=np.sum(use&(p==a));wrong=np.sum(use&(p!=a))
            ranking.append((float(th),gap,int(good),int(wrong)))
    return dict(
      high_precision=max((v for v in ranking if v[3]==0),key=lambda v:(v[2],-v[0],-v[1])),
      one_error=max((v for v in ranking if v[3]<=1),key=lambda v:(v[2],-v[0],-v[1])),
      exploratory=max(ranking,key=lambda v:(v[2]-3*v[3],v[2],-v[3])),
      positives=int((a>0).sum()),negatives=int((a<0).sum()),forced_top1=int((a==p).sum()))

def fit(a):
    cv.setNumThreads(1);torch.set_num_threads(a.threads)
    exclude=set(a.withhold)
    if set(a.train)&set(a.calibration):raise ValueError('fit/calibration episode leak')
    mark=perf_counter()
    train,counts=build(a,a.train,exclude,a.view_cap,not a.no_noise,keep_frame_holds=True)
    cal,counts_cal=build(a,a.calibration,exclude,a.view_cap,False,keep_frame_holds=True)
    prior=np.r_[PRIOR,-1.];w=prior.copy();hist=[]
    for j in range(a.rounds):
        X,y,wt,used=derive(train,w[:-1],w[-1],challenges=a.hard_negatives)
        w,r=irls(X,y,wt,w,prior,np.r_[np.full(len(PRIOR),a.lam),a.lam/3])
        hist.append(dict(r,stage=j+1,samples=used))
    head=calibrate(cal,w[:-1],w[-1]);prior_cal=calibrate(cal,prior[:-1],prior[-1])
    d=dict(feature_names=NAMES,coefficients=f32(w[:-1]).tolist(),intercept=float(w[-1]),
        train=a.train,calibration=a.calibration,withheld=sorted(exclude),withhold_all_raw_slots=True,
        train_source_rows=len(train.names),train_counts=counts,calibration_counts=counts_cal,
        train_species=sorted({s for s in train.labels if s>0}),replay_checks=dict(held_inside_labels=bool(set(train.labels)&exclude)),
        calibration_weighted=head,calibration_prior=prior_cal,solver=hist,
        settings=dict(lag=a.lag,view_cap=a.view_cap,rng_seed=a.seed,noise=not a.no_noise,
                      lam=a.lam,hard_negatives=a.hard_negatives,rounds=a.rounds),
        elapsed_s=round(perf_counter()-mark,3))
    if d['replay_checks']['held_inside_labels'] or any(exclude&set(v)for v in train.species.values()):
        raise AssertionError('withheld species was used in the fit')
    with a.out.open('x')as out:json.dump(d,out,indent=2);out.write('\n')
    print(json.dumps(dict(train_counts=counts,calibration_counts=counts_cal,
                  train_source_rows=len(train.names),high_precision=head['high_precision'],
                  exploratory=head['exploratory'],elapsed_s=d['elapsed_s'])))

def cli():
    p=ArgumentParser(description=__doc__)
    for n in ('rom','bank','corpus','out'):p.add_argument(n,type=Path)
    p.add_argument('--train',nargs='+',required=True)
    p.add_argument('--calibration',nargs='+',required=True)
    p.add_argument('--withhold',nargs='+',type=int,default=[3,88])
    p.add_argument('--rounds',type=int,default=4);p.add_argument('--hard-negatives',type=int,default=5)
    p.add_argument('--lag',type=int,default=4);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--view-cap',type=int,default=24);p.add_argument('--seed',type=int,default=100106)
    p.add_argument('--lam',type=float,default=.005);p.add_argument('--no-noise',action='store_true')
    fit(p.parse_args())

if __name__=='__main__':cli()
