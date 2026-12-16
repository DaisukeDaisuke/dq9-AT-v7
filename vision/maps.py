"""ROM-title lookup, scrolling ROM reference registration and tracked jewels."""
from functools import lru_cache
from math import hypot
import cv2 as cv
import numpy as np

from player.movement import bounds
from vision.titles import AnchoredTitles, load_font
from rom.terrain import scene_envelope


def patch_sites(h,w,span):
    for y in range(4,h-span+1,span//2):
        for x in range(4,w-span+1,span//2):
            yield x,y,x+span,y+span


def gray(image,bgr=True):
    return cv.cvtColor(image,cv.COLOR_BGR2GRAY if bgr else cv.COLOR_RGB2GRAY)


def best_match(large,small):
    h,w=small.shape
    if h>large.shape[0] or w>large.shape[1] or small.std()<5:
        return None
    _,score,_,p=cv.minMaxLoc(cv.matchTemplate(large,small,cv.TM_CCOEFF_NORMED))
    return score,*p


class Reference:
    def __init__(self,image):
        self.rgb=image[:,:,::-1].copy()
        self.gray=gray(image,False)
        # 15-bit transparent index: the game composites parchment here.
        # The raw tile dump intentionally paints it magenta, not a map colour.
        transparent=(image[:,:,0]>225)&(image[:,:,1]<30)&(image[:,:,2]>225)
        self.gray[transparent]=183
        h,w=self.gray.shape
        self.sites=[]
        for span in (32,24):
            best=sorted(patch_sites(h,w,span),key=lambda p:-self.gray[p[1]:p[3],p[0]:p[2]].std())
            for p in best:
                if not any(hypot(p[0]-x,p[1]-y)<.75*span for x,y,*_ in self.sites):
                    self.sites.append(p)
                if len(self.sites)>=6:break

    def overlap(self,s,x,z):
        # Map position = screen position + shift. Exclude title and HUD.
        sh,sw=s.shape;h,w=self.gray.shape
        x0,y0,x1,y1=max(4,-x),max(16,-z),min(sw-4,w-x),min(sh-17,h-z)
        if x1-x0<20 or y1-y0<20:return None
        return (x0,y0,x1,y1,self.gray[z+y0:z+y1,x+x0:x+x1],s[y0:y1,x0:x1])

    def score(self,s,x,z):
        o=self.overlap(s,x,z)
        if not o:return -1.
        x0,y0,x1,y1,a,b=o
        if min(a.std(),b.std())<6:return -1.
        score=float(cv.matchTemplate(b,a,cv.TM_CCOEFF_NORMED)[0,0])
        # Stronger than a single tiny patch, while not penalizing small maps
        # merely for scaling their native image to a blank background.
        if a.size<850:return score-.17
        return score

    def register(self,s,prior=None):
        proposals=set()
        if prior:
            x,y=prior
            local=[(self.score(s,x+a,y+b),x+a,y+b) for a,b in
                   [(0,0),(-1,0),(1,0),(0,1),(0,-1),(-2,0),(2,0),(0,-2),(0,2),(-4,0),(4,0),(0,-4),(0,4)]]
            top=max(local)
            if top[0]>.78:return top
            proposals.update((x,y) for k,x,y in local if k>.40)
        # Either the entire ROM map is within the screen or the camera shows
        # part of a larger map. Try both directions with 1px registration.
        for x0,y0,x1,y1 in [(10,18,245,170),(16,65,240,135),(55,29,201,147),
                            (25,20,105,150),(154,24,230,150)]:
            r=best_match(self.gray,s[y0:y1,x0:x1])
            if r and r[0]>.40:proposals.add((r[1]-x0,r[2]-y0))
        show=s[16:175,4:252]
        for x0,y0,x1,y1 in self.sites:
            r=best_match(show,self.gray[y0:y1,x0:x1])
            if r and r[0]>.45:proposals.add((x0-r[1]-4,y0-r[2]-16))
        if not proposals:return (-1.,0,0)
        return max((self.score(s,x,y),x,y) for px,py in proposals
                   for x,y in [(px,py),(px+1,py),(px-1,py),(px,py+1),(px,py-1)])

    def jewels(self,screen,shift):
        s=gray(screen)
        overlap=self.overlap(s,*shift)
        if not overlap:return []
        x,y,r,b,ref,obs=overlap
        # Recover a black 5px diamond even when nearby follower jewels
        # connect at the threshold. Subtract the registered, blurred terrain
        # and find separate centres before considering the pigment.
        ref=cv.GaussianBlur(ref,(3,3),.63).astype(np.float32)
        obs_f=obs.astype(np.float32)
        gain=float(np.clip(np.median(obs)/(np.median(ref)+1.),.43,1.5))
        res=np.maximum(0.,ref*gain-obs_f)
        res[obs_f>95*gain]*=.24
        kernel=np.array([[0,0,1,0,0],[0,1,2,1,0],[1,2,4,2,1],[0,1,2,1,0],[0,0,1,0,0]],np.float32)
        kernel/=kernel.sum()
        saliency=cv.filter2D(res,-1,kernel)
        peaks=(saliency==cv.dilate(saliency,None))&(saliency>32*gain)&(obs_f<105*gain)
        out=[]
        found=[]
        yy,xx=np.nonzero(peaks)
        for c,d in sorted(zip(xx,yy),key=lambda q:-saliency[q[1],q[0]]):
            if any(hypot(c-u,d-v)<3.4 for u,v in found) or not (3<=c<obs.shape[1]-3 and 3<=d<obs.shape[0]-3):
                continue
            local=obs_f[d-3:d+4,c-3:c+4]
            dark=local<91*gain
            if not 5<=dark.sum()<=40:
                continue
            if np.median(local[[0,-1],:])<np.median(local[2:5,2:5])+14*gain and np.median(local[:,[0,-1]])<np.median(local[2:5,2:5])+14*gain:
                continue
            center=screen[y+d-1:y+d+2,x+c-1:x+c+2].astype(np.float32)
            # Central pixels are less contaminated by parchment than the
            # edge of a connected component. Require dark red/green/blue.
            chroma=float(np.percentile(np.ptp(center,axis=2),60))
            found.append((c,d))
            out.append(dict(pixel=[int(x+c),int(y+d)],area=int(dark.sum()),
                            chroma=round(chroma/gain,1),strength=round(float(saliency[d,c])/gain,2)))
            if len(out)>=16:break
        return out


class MapReader:
    def __init__(self,assets,rom,allowed=None,stable_marker=False):
        self.assets=assets
        self.rom=rom
        self.font=load_font(rom)
        self.titles=AnchoredTitles(self.font,assets.names)
        self.refs={}
        self.allowed=None if allowed is None else frozenset(allowed)
        self.previous=None
        self.anchor=None
        self.last_change=None
        self.old_map=None
        self.world_direction=None
        self.stable_marker=stable_marker
        self.tentative=None
        self.blank=False
        self.stable=0
        self.cached_title=None
        self.cached_band=None
        self.aliases=()

    def reference(self,image):
        if image not in self.refs:
            self.refs[image]=Reference(self.assets.images[image])
        return self.refs[image]

    def read(self,s,t,direction=None):
        gs=gray(s)
        band=gs[:14]
        if self.cached_band is None or cv.norm(band,self.cached_band,cv.NORM_L1)/band.size>2.5:
            self.cached_title=self.titles.read(s)
            self.cached_band=band.copy()
        title=self.cached_title
        if gs[18:170].std()<5 or gs[18:170].mean()<18:
            self.blank=True
            return None
        if title:
            pool=set(title['keys'])
            if self.allowed is not None:
                pool &= self.allowed
        elif self.previous and not self.blank:
            pool={self.previous['key']}
        else:
            return None
        candidates=[]
        registered={}
        for key in sorted(pool):
            cfg=self.assets.configs.get(key)
            if not cfg or cfg['mode']==4:continue
            p=self.previous if self.previous and self.previous['key']==key else None
            name=cfg['image']
            ref=self.reference(name)
            if name not in registered:
                registered[name]=ref.register(gs,p and p['shift'])
            score,x,z=registered[name]
            candidates.append((score,key,x,z,ref,cfg))
        if not candidates:return None
        candidates.sort(key=lambda v:v[0],reverse=True)
        score,key,x,z,ref,cfg=candidates[0]
        if score < (.61 if title else .81):
            return None
        peers=[row for row in candidates if row[0]>=score-.075]
        if len(peers)>1:
            supported=[]
            for row in peers:
                _,candidate,a,b,ref,config=row
                limits=scene_envelope(self.rom,candidate)
                if not limits:
                    supported.append(row)
                    continue
                jewels=[j for j in ref.jewels(s,(a,b)) if j['chroma']<=41]
                if not jewels:
                    supported.append(row)
                    continue
                x0,z0=config['origin']
                positions=[(j['pixel'][0]+a-x0,j['pixel'][1]+b-z0) for j in jewels]
                # Conservative window in ROM marker pixels, plus world
                # margin. Never treat footprint *interior* as a match.
                safe=4*4096
                if any(all(bounds(n-2,config['scale'])[0]<=hi+safe and
                           bounds(n+2,config['scale'])[1]>=lo-safe
                           for n,(lo,hi) in zip(pt,limits)) for pt in positions):
                    supported.append(row)
            if supported:
                peers=supported
            else:
                return dict(key=None,choices=[row[1] for row in peers],
                            title=title and title['title'],xz=[])
            old=self.previous and self.previous['key']
            if old and not self.blank:
                stays=[row for row in peers if row[1]==old]
                if stays:
                    peers=stays
            if len(peers)>1 and old:
                linked=[row for row in peers if self.neighbor(old,row[1])]
                if len(linked)==1:
                    peers=linked
            if len(peers)>1:
                # A real new map may be an alias sharing the same artwork
                # and title. In the first second, only a nearby incoming
                # warp can supply independent evidence.
                nearby=[]
                for row in peers:
                    _,candidate,a,b,ref,config=row
                    for j in ref.jewels(s,(a,b)):
                        if j['chroma']>41:continue
                        p=[j['pixel'][0]+a-config['origin'][0],j['pixel'][1]+b-config['origin'][1]]
                        for entry in self.assets.entries[candidate]:
                            u=[v*config['scale']/4096**2 for v in entry['raw'][::2]]
                            dis=hypot(*(x-y for x,y in zip(p,u)))
                            dx=p[0]-u[0];dz=p[1]-u[1]
                            toward=direction is None or dis<3 or direction[0]*dx+direction[1]*dz>=-1
                            if dis<7 and toward:
                                nearby.append(candidate)
                if len(set(nearby))==1:
                    peers=[row for row in peers if row[1]==nearby[0]]
            if len(peers)>1:
                self.aliases=tuple(r[1] for r in peers)
                return dict(key=None,choices=list(self.aliases),title=title and title['title'],xz=[])
            score,key,x,z,ref,cfg=peers[0]
        predecessors=[a for a in self.aliases if a==key or self.neighbor(a,key)]
        if len(predecessors)==1:
            backward=predecessors[0]
        else:
            backward=None
        self.aliases=()
        change=self.previous is None or key!=self.previous['key']
        if change or self.blank:
            self.anchor=None
            self.last_change=None
            self.world_direction=None
            self.tentative=None
        if change:
            self.old_map=self.previous and self.previous['key']
            self.stable=0
        self.blank=False
        self.stable+=1
        jewels=ref.jewels(s,(x,z))
        for j in jewels:
            px,pz=j['pixel']
            j['world']=[px+x-cfg['origin'][0],pz+z-cfg['origin'][1]]
        if self.stable_marker and self.anchor and t-self.anchor[0]>.35:
            # Long ambiguous section: don't let a stale anchor exclude all
            # new readings. Reacquire rather than asserting a warp or motion.
            self.anchor=None
            self.last_change=None
            self.world_direction=None
            self.tentative=None
        prior=self.anchor or self.tentative
        max_delta=(t-prior[0])*9*cfg['scale']/4096+3 if prior else None
        def rank(j):
            d=hypot(*(a-b for a,b in zip(j['world'],prior[1]))) if prior else 0
            return .55*j['chroma']+6*d-.09*j['strength']
        qualified=[j for j in jewels if j['chroma']<=41 and
                   (max_delta is None or hypot(*(a-b for a,b in zip(j['world'],prior[1])))<=max_delta)]
        qualified.sort(key=rank)
        hero=qualified if len(qualified)<=1 else [j for j in qualified if rank(j)<rank(qualified[0])+9]
        tentative=()
        if self.stable_marker and self.anchor is None:
            if len(hero)==1 and self.tentative and 0<t-self.tentative[0]<=.25:
                # The two samples agree within the same physical bound.
                self.tentative=None
            elif len(hero)==1:
                tentative=hero
                self.tentative=(t,hero[0]['world'])
                hero=[]
            else:
                self.tentative=None
                tentative=hero
                hero=[]
        markers=[]
        for j in hero:
            cells=[int(round(n)) for n in j['world']]
            j['cell']=cells
            domain=[]
            for n in cells:
                domain.append([bounds(n-1,cfg['scale'])[0],bounds(n+1,cfg['scale'])[1]])
            markers.append(domain)
        if len(hero)==1:
            cell=hero[0]['cell']
            if self.anchor is None or cell!=self.anchor[1]:
                previous=self.anchor
                if previous:
                    delta=[u-v for u,v in zip(cell,previous[1])]
                    self.world_direction=delta
                    # Pixel increases cannot accompany a confident opposite
                    # command unless pose is ambiguous (or collision).
                    # Keep the marker but label the disagreement.
                    j=hero[0]
                    j['dir_agree']=None if direction is None else sum(a*b for a,b in zip(direction,delta))>=0
                self.last_change=[self.anchor[0] if self.anchor else None,t]
            self.anchor=(t,cell)
        info=dict(key=key,choices=[key],title=title and title['title'],score=round(score,4),
                  shift=[x,z],xz=markers,hero=[j['pixel'] for j in hero],
                  cell=hero[0]['cell'] if len(hero)==1 else None,
                  last_pixel_change=self.last_change,world_direction=self.world_direction,stable=self.stable,
                  previous=self.old_map,
                  transition=None if not change or self.old_map is None else self.neighbor(self.old_map,key))
        info['alias_predecessor']=backward
        if tentative:
            info['tentative_hero']=[q['pixel'] for q in tentative]
        self.previous=info
        return info

    def neighbor(self,source,key):
        return any(a['source']==source for a in self.assets.entries[key])


def arrow(bottom,anchor=(128,105)):
    """Blue/cyan control arrow, with a locally recovered origin and axis.

    The touch origin is not fixed at the centre of a player template. Fit the
    shaft excluding the arrowhead/ring, then orient away from the central HUD.
    """
    b,g,r=(a.astype(np.int16) for a in cv.split(bottom))
    mask=((b>142)&(g>68)&(b-r>62)&(g-r>11)&(b-g>5)).astype(np.uint8)
    region=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv.connectedComponentsWithStats(cv.dilate(region,None))
    u,v=anchor
    hits=np.unique(labels[max(0,v-26):v+27,max(0,u-24):u+25])
    choices=[]
    for i in hits:
        if not i or not 38<stats[i,4]<2500:
            continue
        y,x=np.nonzero((labels==i)&(mask!=0))
        points=np.stack([x,y],axis=1).astype(np.float32)
        if len(points)<24:continue
        vx,vy,cx,cy=map(float,cv.fitLine(points,cv.DIST_L1,0,.01,.01).ravel())
        axis=np.array([vx,vy]);centre=np.array([cx,cy])
        projected=(points-centre)@axis
        low,high=np.quantile(projected,[.04,.96])
        if high-low<24:continue
        root,end=centre+low*axis,centre+high*axis
        if np.linalg.norm(end-anchor)<np.linalg.norm(root-anchor):
            root,end=end,root
            axis=-axis
        if np.linalg.norm(root-anchor)>29:
            continue
        dist=np.abs((points-centre)@np.array([axis[1],-axis[0]]))
        thick=np.quantile(dist,.75)
        if thick>4.:continue
        body=points[(dist<3.2)&(projected>low+4)&(projected<high-4)]
        if len(body)<18:continue
        vx,vy,cx,cy=map(float,cv.fitLine(body,cv.DIST_L2,0,.01,.01).ravel())
        if vx*axis[0]+vy*axis[1]<0:vx,vy=-vx,-vy
        strength=float(np.count_nonzero(dist<4.2)/len(points))
        if strength<.65:continue
        choices.append((strength*(1.+min(high-low,122)/300),strength,float(high-low),vx,vy,root.tolist()))
    if not choices:return None
    _,strength,length,vx,vy,root=max(choices)
    return dict(direction=[round(vx,6),round(vy,6)],origin=[round(x,2) for x in root],
                score=round(strength,4),length=round(length,2))
