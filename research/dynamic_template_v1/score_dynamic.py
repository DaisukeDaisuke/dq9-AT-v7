"""Separate crop ranking, candidate coverage and proposal-level MKV detection.

No observation in this program is production proof. Frozen labels are used
after training and never select coefficients or the operating point.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import json,math
from time import perf_counter
import cv2 as cv
import numpy as np
import torch
from resources import Game
from pair_tags import samples
from replay_score import stats
from vision.video_input import frames
from vision.rom_match import RomMatcher,proposals,expanded,command_overlay,overlaps_overlay
from view_head import PRIOR,NAMES,References,Similarity,from_file,screen_inputs
from learn_compare import MAP,allowed_map,core_box
from direct_match import AffineLuma

def bank_get(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k]for k in ('views','bounds','bgra')}
def lineage(primary,late=None):
    if not late:return primary
    s={int(str(k).partition('_')[0])for k in late['views']}
    keep=[j for j,k in enumerate(primary['views'])if int(str(k).partition('_')[0])not in s]
    use=[j for j,k in enumerate(late['views'])if '_bind_'not in str(k) and '_appear0_'not in str(k)]
    out={k:np.concatenate([primary[k][keep],late[k][use]]) for k in ('views','bounds','bgra')}
    if not use:raise ValueError('no runtime references loaded')
    return out
def iou(a,b):
    x,y,w,h=a;u,v,j,k=b
    inter=max(0,min(x+w,u+j)-max(x,u))*max(0,min(y+h,v+k)-max(y,v))
    size=w*h+j*k-inter
    return inter/max(1,size)
def root(b):x,y,w,h=b;return x+w/2,y+h
def rank(bank,ids,v):
    sp=bank[ids]
    kinds=np.unique(sp);g=np.stack([v[sp==k].max(axis=0)for k in kinds])
    order=np.argsort(-g,axis=0,kind='stable')
    best=np.take_along_axis(g,order,axis=0)
    return kinds[order],best

class Bench:
    def __init__(self,a,base,late):
        self.a=a;self.game=Game(a.rom)
        refs=lineage(base,late)
        self.r=References(refs); self.old=RomMatcher(refs)
        self.aff=AffineLuma(self.old)
        self.analytic=Similarity(PRIOR,-1.)
        self.model=from_file(a.weights)
        self.clone=from_file(a.control_weights) if a.control_weights else None
        self.w=json.loads(a.weights.read_text())
        self.control=json.loads(a.control_weights.read_text())if a.control_weights else None
        self.modes=['legacy','affine','analytic','dynamic']+(['dynamic_no_aug']if self.clone else [])
    @lru_cache(None)
    def refs(self,k,spec=None):
        species=allowed_map(self.game,k) if spec is None else set(spec)
        ix=self.r.selected(species,self.a.view_cap)
        return ix,self.r.subset(ix),species
    def get(self,screen,boxes,key,allow=None):
        ids,ref,species=self.refs(key,allow)
        timing={}
        if self.a.legacy_full:
            start=perf_counter();ix,s,_=self.old.compare(screen,boxes,species)
        else:
            # Same view budget for old and new. The old comparison still
            # scans all views internally; subset its result before scoring.
            start=perf_counter();full,sv,_=self.old.compare(screen,boxes,species)
            j=np.searchsorted(full,ids)
            if not np.array_equal(full[j],ids):
                # Dynamic append may change index order.
                tab={k:i for i,k in enumerate(full)}
                j=np.array([tab[k]for k in ids],int)
            ix=ids;s=sv[j]
        timing['legacy']=(perf_counter()-start)*1000
        start=perf_counter()
        ix0,f=self.aff.scores(screen,boxes,species)
        if not self.a.legacy_full:f=f[j];ix0=ids
        timing['affine']=(perf_counter()-start)*1000
        start=perf_counter()
        query=screen_inputs(screen,boxes)
        with torch.no_grad():
            feat=self.model.features(*ref,*query)
            d=(feat@self.model.coefficients+self.model.intercept).numpy()
            pr=(feat@self.analytic.coefficients+self.analytic.intercept).numpy()
            cf=None if self.clone is None else (feat@self.clone.coefficients+self.clone.intercept).numpy()
        timing['dynamic_total']=(perf_counter()-start)*1000
        out=dict(legacy=rank(self.old.species,ix,s),affine=rank(self.old.species,ix0,f),
                 analytic=rank(self.r.species,ids,pr),dynamic=rank(self.r.species,ids,d))
        if cf is not None:out['dynamic_no_aug']=rank(self.r.species,ids,cf)
        return out,timing
    def op(self,mode,protocol):
        if mode in ('legacy','affine'):return (.65,.0) if protocol=='high_precision' else (.55,.04)
        m=self.control if mode=='dynamic_no_aug' else self.w
        if mode=='analytic':x=m['calibration_prior'][protocol]
        else:x=m['calibration_weighted'][protocol]
        return float(x[0]),float(x[1])

def stats_by_truth(tables,items,key):
    r={}
    for p,(s,v) in tables.items():
        by=defaultdict(Counter)
        for j,truth in enumerate(items):
            if not truth:continue
            ix=np.flatnonzero(s[:,j]==truth)
            if not len(ix):continue
            n=by[str(truth)]
            n['n']+=1
            n['top1']+=int(ix[0]==0)
            n['top3']+=int(ix[0]<=2)
            n['wrong_type']+=int(ix[0]>0)
        r[p]=by
    return r

def tally_add(adv,src):
    for mid,m in src.items():
        for k,val in m.items():adv[mid][k].update(val)

def one_to_one(gt,em,roi):
    # Ground root proximity + type match, no unmatched proposal upgrades.
    edges=[(math.dist((x,y),root(b)),j,h)
           for j,(s,x,y) in enumerate(gt)for h,(b,p,w) in enumerate(em)if s==p and math.dist((x,y),root(b))<=roi]
    p0=set();q0=set()
    for d,j,h in sorted(edges):
        if j not in p0 and h not in q0:p0.add(j);q0.add(h)
    return dict(tp=len(p0),fp=len(em)-len(q0),fn=len(gt)-len(p0))

def emitted(boxes,s,z,the,delta):
    gap=z[0]-z[1] if len(z)>1 else np.full(len(boxes),99)
    pool=[(b,int(s[0,j]),float(z[0,j]))for j,b in enumerate(boxes)if z[0,j]>=the and gap[j]>=delta]
    keep=[]
    for b,p,w in sorted(pool,key=lambda x:-x[2]):
        if all(iou(b,q)<.27 and math.dist(root(b),root(q))>=10 for q,_,_ in keep):
            keep.append((b,p,w))
    return keep

def fixed_candidates(im,a):
    hud=command_overlay(im)
    options=list(proposals(im))
    if a.expanded:options.extend(expanded(im))
    return [b for b in dict.fromkeys(options) if not overlaps_overlay(b,hud)]

def shaped_root(x,y,kref):
    # Same generic size/offset search for all contenders; no species label is
    # fed into proposal formation (only the known *pixel* diagnostic centre).
    return sorted(set((int(x-w/2+dx),int(y-h+dy),w,h)
                      for w,h in ((10,10),(14,18),(21,23),(28,32),(40,42),(47,49))
                      for dx,dy in ((0,0),(-3,1),(3,1),(0,-4),(0,5))
                      if 2<=int(x-w/2+dx) and int(x+w/2+dx)<=254 and 4<=int(y-h+dy) and int(y+dy)<=190))
def framed_label_data(a):
    plans=defaultdict(dict);labels={}
    for f in a.truth:
        for k,l in json.loads(f.read_text()).items():
            if k in labels:raise ValueError('same frozen clip supplied twice')
            labels[k]=l
    for f in a.plan:
        for k,d in json.loads(f.read_text()).items():
            if k in plans and plans[k]:raise ValueError('same sample plan twice')
            plans[k]=d
    for k,l in labels.items():
        planned={int(math.floor(t*15+.50001))for t in plans[k]['points']}
        ts=planned-{int(x)for x in l['excluded']}
        if not {int(t)for t in l['targets']}<=planned:
            raise ValueError(('target outside scored frame set',k,set(map(int,l['targets']))-ts))
        yield k,l,ts
def realbench(a,b):
    stats0={}
    for name,l,ts in framed_label_data(a):
        inside=Counter();frame_results=[];timing=defaultdict(list);observed=set()
        crop_rank=defaultdict(lambda:defaultdict(Counter))
        det=defaultdict(Counter);bysp=defaultdict(lambda:defaultdict(Counter))
        t0=max(0.,(min(ts)-3)/15)
        for t,_,im in frames(a.mkvs/(name+'.mkv'),t0,(max(ts)-min(ts)+9)/15,15):
            key=round(t*15)
            if key not in ts:continue
            if key in observed:raise ValueError('two frames on a planned recipe')
            observed.add(key)
            tag=l['maps'].get(str(key),l['default'])
            targets=l['targets'].get(str(key),[])
            if tag not in MAP.values():raise ValueError(('unexpected evaluation-map label',tag,name))
            boxes=fixed_candidates(im,a)
            inside['frames']+=1
            inside['raw_boxes']+=len(boxes);inside['gt']+=len(targets)
            nearby_any=[]
            for s,x,y in targets:
                yes=any(math.dist((x,y),root(box))<=a.radius for box in boxes)
                nearby_any.append(yes);inside['gt_with_near_proposal']+=int(yes)
            base_scores,dur=b.get(im,boxes,tag) if boxes else ({},{})
            for m,time in dur.items():timing[m].append(time)
            for mode in b.modes:
                for op in ('high_precision','exploratory'):
                    em=emitted(boxes,*base_scores[mode],*b.op(mode,op)) if boxes else []
                    table=one_to_one(targets,em,a.radius)
                    det[mode+'@'+op].update(table)
                if boxes:
                    cl,z=base_scores[mode]
                    for s,x,y in targets:
                        ii=[j for j,v in enumerate(boxes)if math.dist((x,y),root(v))<=a.radius]
                        if not ii:continue
                        j=ii[int(np.argmax(z[0,ii]))];bysp[mode][str(s)]['near']+=1
                        bysp[mode][str(s)]['top1']+=int(cl[0,j]==s)
            ranked_probe=[]
            for s,x,y in targets:
                boxes0=shaped_root(x,y,tag);rec={}
                if not boxes0:continue
                pt,_=b.get(im,boxes0,tag)
                for mode,(cl,z) in pt.items():
                    lead_by_kind={}
                    for ki,zo in zip(cl.ravel(),z.ravel()):
                        ki=int(ki);lead_by_kind[ki]=max(float(zo),lead_by_kind.get(ki,-1e9))
                    top=sorted(lead_by_kind,key=lambda i:(-lead_by_kind[i],i))
                    info=crop_rank[mode][str(s)];info['n']+=1
                    info['top1']+=int(top[0]==s);info['top3']+=int(s in top[:3])
                    rec[mode]=dict(type_top=top[:3],margin=round(lead_by_kind[top[0]]-lead_by_kind[top[1]],4),
                                   match=round(lead_by_kind.get(s,-99.),4))
                ranked_probe.append(dict(species=s,pixel=[x,y],rank=rec))
            frame_results.append(dict(t=t,map=tag,target_count=len(targets),raw_boxes=len(boxes),
                                      covered=nearby_any,root_guided=ranked_probe))
        if ts!=observed:raise ValueError(('missing annotated frames',name,sorted(ts-observed)))
        stats0[name]=dict(counts=inside,proposal_detector=det,runtime_ms={k:stats(v)for k,v in timing.items()},
                            root_guided=crop_rank,only_proposal_covered=bysp,frames=frame_results)
    return stats0

def teacherbench(a,b):
    out={}
    for name in a.episodes:
        totals=Counter();mid=defaultdict(lambda:defaultdict(Counter));timing=defaultdict(list)
        for im,mask,tag in samples(a.corpus/name):
            if not tag['reliable']:continue
            # Positive boxes are measured from the teacher mask, not manually
            # selected after seeing scores. No TF estimates of proposal recall.
            boxes=[];species=[]
            for q in tag['actors']:
                c=core_box(q['body_bbox'])
                if c is not None and not q['inspect']:
                    boxes.append(c);species.append(q['species'])
            if not boxes:continue
            preds,t=b.get(im[192:],boxes,MAP[tag['raw']['map']])
            for m,h in t.items():timing[m].append(h)
            totals['gt']+=len(boxes);totals['frames']+=1
            tally_add(mid,stats_by_truth(preds,species,tag['raw']['map']))
        out[name]=dict(counts=totals,teacher_crop_ranking=mid,runtime_ms={k:stats(v)for k,v in timing.items()})
    return out

def cli():
    p=ArgumentParser(description=__doc__)
    for n in ('rom','bank','weights'):p.add_argument(n,type=Path)
    p.add_argument('--unseen-bank',type=Path);p.add_argument('--control-weights',type=Path)
    p.add_argument('--mkvs',type=Path);p.add_argument('--truth',type=Path,nargs='+')
    p.add_argument('--plan',type=Path,nargs='+');p.add_argument('--episodes',nargs='+')
    p.add_argument('--corpus',type=Path);p.add_argument('--radius',type=int,default=18)
    p.add_argument('--view-cap',type=int,default=24);p.add_argument('--legacy-full',action='store_true')
    p.add_argument('--expanded',action='store_true');p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();cv.setNumThreads(1);torch.set_num_threads(a.threads)
    b=Bench(a,bank_get(a.bank),bank_get(a.unseen_bank)if a.unseen_bank else None)
    out=dict(truth_kind="private ROM A/B crop and/or frozen MKV point labels",
             budgets=dict(view_cap=a.view_cap,legacy_full=a.legacy_full,expanded=a.expanded,
                          late_assets=bool(a.unseen_bank),threads=a.threads,radius=a.radius))
    if a.episodes:out['teacher']=teacherbench(a,b)
    if a.truth:out['real_mkv']=realbench(a,b)
    print(json.dumps(out,indent=2))
if __name__=='__main__':cli()
