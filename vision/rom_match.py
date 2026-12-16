"""ROM field poses vs one DS frame. No timestamps, tracks, AT or game state."""
import cv2
import numpy as np


SIDE = 16


def level(image):
    """Bounded black-level and gain correction for globally washed-out input."""
    # Estimate channel offsets separately, but use ONE gain to preserve hue.
    # Leave normal exposures alone and never stretch a nearly flat frame.
    hist = np.array([np.bincount(c.ravel(),minlength=256) for c in cv2.split(image)])
    cdf = hist.cumsum(axis=1)
    n = image.shape[0]*image.shape[1]
    low = (cdf < n*.001).sum(axis=1)
    high = (cdf < n*.999).sum(axis=1)
    span = np.median(high-low)
    if not 80 < span < 170:
        return image
    lut = (np.arange(256)[:,None]-low)*min(1.65,215/span)
    return cv2.LUT(image,np.clip(np.rint(lut),0,255).astype(np.uint8)[None])


def command_overlay(bgr):
    """Recognize the native field command feather, not a capture layout.

    It stays in the same place on the lower DS framebuffer independently
    of the map, playback source, scroll, or whether an arrow is present.
    Do not veto the region when the HUD is hidden.
    """
    zone=bgr[11:37,212:246]
    patch=zone.astype(np.int16)
    b,g,r=cv2.split(patch)
    white=((g>=171)&(b>=194)&(r>=143)&(b-r<95)).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(white)
    if not any(8<=w<=23 and 5<=h<=18 and 24<=n<=110
               for x,y,w,h,n in stats[1:]):
        return None
    if ((b>130)&(b-r>52)&(b-g>17)).sum()<6:
        return None
    return (214,14,243,35)


def overlaps_overlay(box,hud):
    if hud is None:return False
    u,v,r,b=hud
    x,y,w,h=box
    inter=max(0,min(x+w,r)-max(x,u))*max(0,min(y+h,b)-max(y,v))
    return inter>=.20*w*h and x+w*.5>=u-2 and y+h*.5<=b+7


def continuous_background(image,box):
    """Abstain when left/right surroundings reproduce most of this box."""
    x,y,w,h=box
    border=max(4,w//2)
    if y<2 or x-border<2 or x+w+border>254:return False
    crop=image[y:y+h,x:x+w].astype(np.float32)
    center=np.median(crop,axis=1)
    u=np.linspace(0.,1.,w,dtype=np.float32).reshape(1,w,1)
    sides=[]
    for a,b in ((x-border,x),(x+w,x+w+border)):
        profile=np.median(image[y-2:y+h+2,a:b],axis=1)
        samples=[profile[i:i+h] for i in range(5)]
        sides.append(min(samples,key=lambda v:np.abs(v-center).mean()))
    fill=sides[0][:,None]*(1-u)+sides[1][:,None]*u
    significance=(np.max(np.abs(crop-fill),axis=2)>43).mean()
    return significance<.13


def proposals(bgr):
    # DS outlines survive where broad floor shadows and drifting fog do not.
    diff = cv2.absdiff(bgr, cv2.GaussianBlur(bgr, (5,5), 1.1))
    high = np.maximum.reduce(cv2.split(diff))
    _,g,r = cv2.split(bgr)
    red = cv2.subtract(r,g)
    for plane,threshold in ((high,12), (high,20), (high,8), (high,16), (high,6), (red,45)):
        binary = (plane > threshold).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(binary, None))
        for x,y,w,h,area in stats[1:].tolist():
            if min(w,h) < 9 or max(w,h) > 98 or area < .32*w*h or area < 65:
                continue
            if not .28 < w/h < 2.5:
                continue
            # The persistent command icon is itself a crisp white silhouette.
            if x+w/2 > 209 and y+h/2 < 38:
                continue
            yield x+2,y+2,w-4,h-4


def expanded(image):
    """Proposal evidence only. Model matching is still against ROM poses."""
    b,g,r=cv2.split(image)
    # Tiny salient parts can seed a box even when foliage connects the
    # silhouette to the background, or the body is partly clipped.
    # A dark saturated green body can be left connected to brightly lit
    # grass in a pure opponent channel. This is a proposal, not a label.
    lum=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    vegetation=cv2.subtract(g,r)
    dark_green=(r<38)&(g>=41)&(cv2.subtract(g,b)>=18)&(lum<143)
    dark=np.where(dark_green,vegetation,0).astype(np.uint8)
    planes=(cv2.subtract(b,g),cv2.subtract(r,g),vegetation,dark)
    for plane in planes:
        for limit in (21,45,70):
            mask=(plane>limit).astype(np.uint8)
            _,_,stats,_=cv2.connectedComponentsWithStats(mask)
            for x,y,w,h,n in stats[1:]:
                if not (9<=n<=1250 and 3<=w<=50 and 3<=h<=57):continue
                if w*h>3.5*n or (x>212 and y<33):continue
                for ax,ay in ((.20,.23),(.12,.42),(.37,.42)):
                    if min(w,h)<5 and max(w,h)<9 and ax!=.20:continue
                    u=max(2,int(x-ax*w)-1);v=max(2,int(y-ay*h)-1)
                    x1=min(254,int(x+(1+ax)*w)+2);y1=min(190,int(y+(1+ay)*h)+3)
                    if 7<=min(x1-u,y1-v)<=max(x1-u,y1-v)<=85:
                        yield u,v,x1-u,y1-v


def edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    # Four unsigned orientations. Keep axes separate through comparison.
    norm = np.sqrt(x*x+y*y+1)
    bins = [x, y, (x+y)*.7071, (x-y)*.7071]
    hist = cv2.merge([(a/norm)**4 * np.minimum(norm, 150) for a in bins])
    smooth = cv2.GaussianBlur(hist,(5,5),.9)
    return smooth.reshape(-1)/max(cv2.norm(smooth),1)


def patch(image):
    b,g,r = cv2.split(image)
    return (b+2*g+r).ravel()/4, np.stack([b-g,r-g]).ravel(), edges(image)


def peaks(color):
    # Tolerate a moving wing or crest: compare upper tails, not the exact
    # location of each saturated texel. Interpolation reduces peak saturation.
    b,r = np.split(color,2,axis=1)
    hues = np.stack([r,r-b,-b,-r,b-r,b,(b+r)/2],axis=1)
    return np.maximum(np.partition(hues,-8,axis=2)[:,:,-8],0)


def dot(a,b):
    return cv2.gemm(a,b,1,None,0,flags=cv2.GEMM_2_T)


class RomMatcher:
    def __init__(self, bank, threshold=.65):
        self.threshold = threshold
        self.keys = bank['views'].tolist()
        self.species = np.array([int(k.split('_')[0]) for k in self.keys])
        self.bounds = bank['bounds'].astype(np.float32)
        imgs = []
        masks = []
        for image in bank['bgra']:
            x,y,w,h = cv2.boundingRect(image[:,:,3].copy())
            tile = image[y:y+h,x:x+w].astype(np.float32)
            alpha = tile[:,:,3:4]/255
            def resize(a):
                return cv2.resize(a, (SIDE,SIDE), interpolation=cv2.INTER_AREA)
            masks.append(resize(alpha).ravel())
            imgs.append(patch(resize(tile[:,:,:3]*alpha + 100*(1-alpha))))
        self.mask = np.array(masks)
        self.mask /= self.mask.sum(axis=1,keepdims=True)
        self.color_mask = np.tile(self.mask,(1,2))*.5
        gray, color, self.edge = map(np.stack,zip(*imgs))
        centered = gray - (gray*self.mask).sum(axis=1,keepdims=True)
        self.texture = centered*self.mask / np.sqrt((centered**2*self.mask).sum(axis=1,keepdims=True)+1)
        self.peaks = peaks(color)
        # Classify the model, not a single pose (a stretched appearance
        # animation must not bypass the low-colour checks).
        self.small_gray = np.zeros(len(self.keys),bool)
        for sid in np.unique(self.species):
            same = self.species==sid
            self.small_gray[same] = (np.median(self.bounds[same,2:].max(axis=1))<14 and
                                     np.median((self.peaks[same]**2).sum(axis=1))<4000)
        self.chroma = color*self.color_mask
        self.energy = (color*self.chroma).sum(axis=1,keepdims=True)

    def compare(self, image, boxes, allowed):
        patches = []
        for x,y,w,h in boxes:
            crop = image[y:y+h,x:x+w]
            tile = cv2.resize(crop,(SIDE,SIDE),interpolation=cv2.INTER_AREA)
            patches.append(patch(tile.astype(np.float32)))
        gray,color,edge = map(np.stack,zip(*patches))
        idx = np.flatnonzero(np.isin(self.species,list(allowed))) if allowed is not None else np.arange(len(self.keys))
        m = self.mask[idx]
        variance = dot(m,gray**2)-dot(m,gray)**2
        texture = dot(self.texture[idx],gray)/np.sqrt(np.maximum(variance,0)+36)
        contour = dot(self.edge[idx],edge)
        # Estimate attenuation without amplifying almost grey noise.
        c = dot(self.chroma[idx],color)
        scale = np.clip(c/(self.energy[idx]+1),.35,1.2)
        residual = dot(self.color_mask[idx],color**2) + scale*(scale*self.energy[idx]-2*c)
        hue = np.exp(-np.maximum(residual,0)/900)
        x,y,w,h = np.array(boxes,np.float32).T
        width,height = self.bounds[idx,2:].T
        ratio = np.log(w/width[:,None])
        vertical = np.log(h/height[:,None])
        size = (ratio+vertical)/2 - np.log(1.08+.005*(y+h/2))
        penalty = .55*size**2 + .32*(ratio-vertical)**2
        score = .38*contour + .32*texture + .30*hue - penalty
        ref = self.peaks[idx]
        obs = peaks(color)
        energy = (ref**2).sum(axis=1,keepdims=True)
        cross = dot(ref,obs)
        atten = np.clip(cross/(energy+1),.48,1.15)
        error = (obs**2).sum(axis=1) + atten*(atten*energy-2*cross)
        agreement = np.exp(-np.maximum(error,0)/3000)
        score += np.where(energy>15000,.27*(agreement-.36),0)
        # A yellow/brown party member can fit the crest geometry but lacks
        # the template's red peak. Do not reward that weak-colour fit.
        missing = np.maximum(0,.45*ref[:,0,None]-obs[:,0])
        score -= np.where(energy>15000,.006*missing,0)
        # Tiny neutral models: a green/blue veil may dominate both opponent
        # planes. Compare their spread rather than their absolute offset.
        # Require directional agreement too (a wall corner can have high NCC).
        neutral = self.small_gray[idx,None]
        variation = color.reshape(len(boxes),2,-1).var(axis=2).mean(axis=1)
        gray_score = .5*contour + .35*texture + .15*np.exp(-variation/400) - penalty
        # A torch or spinning gold medal can also fit the outline, but has
        # strong spatial chroma variation even under a constant veil.
        usable = (contour>=.75) & (variation<225) & (variance>80)
        gray_score -= .05
        if neutral.any():
            # The dark back is less textured than the face. Test contrast
            # against three sides, excluding the variable ground shadow.
            above = []
            for x0,y0,w0,h0 in boxes:
                roi = image[y0-2:y0+h0,x0-2:x0+w0+2]
                above.append(min(np.mean(roi[:2]),np.mean(roi[:,:2]),np.mean(roi[:,-2:])))
            contrast = (np.array(above)-gray.mean(axis=1))/(gray.std(axis=1)+1)
            gray_score += .16*np.clip(contrast,0,1)
        score = np.where(neutral,np.where(usable,gray_score,0),score)
        score = np.where((contour<.7)&(texture<.35),0,np.minimum(score,1.))
        return idx, score, (contour,texture,hue,penalty)

    def locate(self, image, allowed=None, seeds=(), extra=False, weak=None, pigment=(), corroborate=False):
        if image.shape != (192,256,3):
            raise ValueError('expected one DS screen, 256x192 BGR')
        if allowed is not None and not set(self.species).intersection(allowed):
            return []
        extra_proposals=extra
        original=list(proposals(image))
        added=list(expanded(image)) if extra else []
        base=set(original)
        boxes = list(dict.fromkeys([*original,*added,*seeds]))
        candidates={p['xywh']:p for p in pigment}
        hud=command_overlay(image)
        boxes=[b for b in dict.fromkeys([*boxes,*candidates]) if not overlaps_overlay(b,hud)]
        novel=set(added)-base
        thresh=self.threshold if weak is None else weak
        if not boxes:
            return []
        idx, scores, details = self.compare(image,boxes,allowed)
        plain=scores.copy() if candidates else None
        corroborated=set()
        for j,box in enumerate(boxes):
            if box not in base:
                offset=.025 if box not in novel else .015
                scores[:,j]-=offset
                if plain is not None:plain[:,j]-=offset
            if box in candidates:
                c=candidates[box]
                ids=self.species[idx]==c['species']
                # Pigment is support, not replacement truth. Can't promote
                # a candidate without a compatible full-model response.
                good=(scores[:,j]>.37)&ids
                scores[good,j]+=.25*max(0.,c['score']-.58)
                if c.get('core'):
                    # Only a dominant ROM-rendered pigment that accounts
                    # for most of the mask. A hard upper bound ensures the
                    # track still needs a separate repeat before use.
                    scores[ids,j]=np.maximum(scores[ids,j],.61+.35*(c['score']-.925))
                # The RGB masked residual can collapse under genuine game
                # lighting despite a good partial pigment *shape* and good
                # full-ROM texture and edges. Do not replace that residual
                # with a much brighter scene-wide RGB transform. Require
                # corroboration in the corresponding registered box.
                if (corroborate and c['score']>=.85 and c['coverage']>=.49 and
                        c.get('margin',0.)>=.043 and c['chroma']>=.51 and c.get('collar',1.)<.23):
                    edge,tex,_,size=(q[:,j] for q in details)
                    agree=ids&(edge>=.70)&(tex>=.44)&(size<=.20)
                    if agree.any():
                        fused=.42*edge+.30*tex+.27*c['score']-.60*size
                        scores[agree,j]=np.maximum(scores[agree,j],np.minimum(fused[agree],.765))
                        if fused[agree].max()>=.6:corroborated.add(box)
        # Global re-levelling can distort the colour of the party. Use it only
        # to recover small, low-colour candidates. Still compare ALL rivals.
        if self.small_gray[idx].any():
            enhanced = level(image)
            if enhanced is not image:
                extra = [b for b in dict.fromkeys(proposals(enhanced)) if not overlaps_overlay(b,hud)]
                if extra:
                    _,more,_ = self.compare(enhanced,extra,allowed)
                    take = self.small_gray[idx[more.argmax(axis=0)]]
                    boxes.extend(b for b,keep in zip(extra,take) if keep)
                    base.update(b for b,keep in zip(extra,take) if keep)
                    scores = np.hstack([scores,more[:,take]-.04])
                    if plain is not None:plain=np.hstack([plain,more[:,take]-.04])
        hits = []
        for j in np.argsort(-scores.max(axis=0)):
            i = idx[scores[:,j].argmax()]
            score = float(scores[:,j].max())
            if score < thresh:
                break
            sid = int(self.species[i])
            x,y,w,h = boxes[j]
            if extra_proposals and continuous_background(image,boxes[j]):
                continue
            other = scores[self.species[idx]!=sid,j].max(initial=-1)
            for hit in hits:
                u,v,a,b = hit['xywh']
                area = max(0,min(u+a,x+w)-max(u,x))*max(0,min(v+b,y+h)-max(v,y))
                if area > .35*min(a*b,w*h):
                    if hit['species'] != sid and score >= hit['score']-.04:
                        hit['species'] = None
                    break
            else:
                variants=sorted(set(int(v) for v in self.species[idx][scores[:,j]>=max(thresh-.01,score-.055)]))
                hits.append(dict(species=sid if score-other>.04 else None,score=round(score,4),
                                 xywh=[x,y,w,h],foot=[x+w//2,y+h],view=self.keys[i],
                                 options=variants,native_proposal=boxes[j] in base or boxes[j] in novel or boxes[j] in candidates,
                                 appearance_path=('pigment_only' if plain is not None and boxes[j] in candidates and
                                     (plain[self.species[idx]==sid,j].max(initial=-1)<thresh or
                                      plain[self.species[idx]==sid,j].max(initial=-1)-
                                      plain[self.species[idx]!=sid,j].max(initial=-1)<=.04)
                                     else 'template'),
                                 rom_dual=boxes[j] in corroborated and candidates[boxes[j]]['species']==sid,
                                 pigment_core=bool(candidates.get(boxes[j],{}).get('core') and
                                                   candidates[boxes[j]]['species']==sid)))
        return hits
