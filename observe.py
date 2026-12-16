"""Produce editable *proposals* from real frames, never implicit ground truth."""
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np

from player.movement import bounds
from rom.rom_assets import Assets
from vision.rom_match import RomMatcher


def screens(frame):
    h, w = frame.shape[:2]
    if w*384 == h*256:
        image = cv2.resize(frame, (256,384), interpolation=cv2.INTER_AREA)
        return image[:192], image[192:]
    if w*9 == h*16:
        frame = frame[:round(w*3/8)]
    elif w*3 != h*8:
        raise ValueError("expected side-by-side, 16:9 stream or stacked DS screens")
    image = cv2.resize(frame, (512,192), interpolation=cv2.INTER_AREA)
    return image[:, :256], image[:, 256:]


def frames(path, start, seconds, sample):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened() or start < 0 or sample <= 0 or seconds <= 0:
        raise ValueError("check video, start, duration and sample rate")
    try:
        if start and not cap.set(cv2.CAP_PROP_POS_MSEC, start*1000):
            raise ValueError('cannot seek')
        last, due = -1, start
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or t <= last:
                raise ValueError('missing/nonmonotone PTS; remux input with real timestamps')
            last = t
            if t >= start + seconds:
                break
            # Some MKV timebases round decoded 60Hz PTS to milliseconds.
            # An update at 0.033 must not be dropped for a 0.033333 target.
            # Tolerance is smaller than half of any supported sample period.
            eps=min(.00075,.20/sample)
            if t+eps < due:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError('decode failure')
            yield t, *screens(frame)
            due = start+(math.floor((t-start+eps)*sample)+1)/sample
    finally:
        cap.release()


class Maps:
    def __init__(self, assets, keys):
        self.maps = {}
        for key in keys:
            cfg = assets.configs[key]
            if cfg['mode'] == 4:
                raise ValueError('multi-layer reference unsupported')
            ref = cv2.cvtColor(assets.images[cfg['image']], cv2.COLOR_RGB2BGR)
            if ref.shape[0]<152 or ref.shape[1]<235:
                raise ValueError(f'{key}: minimap template too small')
            self.maps[key] = cfg, ref

    def identify(self, top):
        roi = top[18:170, 10:245]
        if roi.std() < 8:
            return None
        results = []
        for key, (cfg, ref) in self.maps.items():
            _, value, _, (x, z) = cv2.minMaxLoc(cv2.matchTemplate(
                ref, roi, cv2.TM_CCOEFF_NORMED))
            results.append((value, key, x, z))
        score, key, x, z = max(results)
        if score < .75 or sum(v > score-.05 for v, *_ in results)>1:
            return None
        cfg, ref = self.maps[key]
        delta = (ref[z:z+152,x:x+235].astype('int16')-roi).mean(2)
        dark = ((roi.max(2)<90) & (delta>50)).astype('uint8')
        _, _, stats, centers = cv2.connectedComponentsWithStats(dark)
        boxes = []
        for s, (cx, cz) in zip(stats[1:], centers[1:]):
            if 3 <= s[4] <= 35 and 2 <= s[2] <= 9 and 2 <= s[3] <= 9:
                box = []
                for v, origin in zip((cx+x,cz+z), cfg['origin']):
                    # Separate marker hypotheses; no convex hull through gaps.
                    m = v-origin
                    box.append([bounds(math.ceil(m-2),cfg['scale'])[0],
                                bounds(math.floor(m+2),cfg['scale'])[1]])
                boxes.append(box)
        return dict(key=key, score=round(score,4), xz=boxes)


def compatible(a, b, dt):
    return (a['species']==b['species'] and
            math.dist(a['foot'], b['foot']) < min(56, 6+220*dt))


def observe(game, path, bank, keys, start, seconds, hz, threshold, log=None, titles=False,
            assets=None,listener=None,pace=False):
    # Require two consistent map samples and two detections. This is a
    # proposal filter, not proof of a real spawn, track or fresh map entry.
    begin = time.perf_counter()
    assets = assets or Assets(game.path)
    maps = Maps(assets, [] if titles else keys)
    if titles:
        from vision.titles import load_font, Titles
        names = Titles(load_font(game.path), assets.names)
        permitted = set(keys)
    allowed = {k: {sp for g in game.groups(k) for sp,w in g['entries'] if w}
               for k in keys}
    with np.load(bank, allow_pickle=False) as data:
        wanted = set().union(*allowed.values())
        selected = [i for i,k in enumerate(data['views']) if int(k.split('_')[0]) in wanted]
        if not selected:
            raise ValueError('bank has no templates for these fields')
        matcher = RomMatcher({k:data[k][selected] for k in ('views','bounds','bgra')},threshold)
    for key, species in allowed.items():
        if not species.issubset(set(matcher.species)):
            raise ValueError(f'rebuild bank including all species for {key}')
    episodes, prev, active, sample = [], None, None, 0
    epoch=time.perf_counter()
    for t, top, bottom in frames(path, start, seconds, hz):
        if pace:
            remaining=t-start-(time.perf_counter()-epoch)
            if remaining>0:
                time.sleep(remaining)
        sample += 1
        if titles:
            title = names.read(top)
            choices = permitted.intersection(title['keys']) if title else set()
            m = dict(key=next(iter(choices)), score=title['score'], xz=[]) if len(choices)==1 else None
        else:
            m = maps.identify(top)
        key = m and m['key']
        detected = [] if not key else matcher.locate(bottom, allowed[key])
        hits = [h for h in detected if h['species'] is not None]
        accepted = []
        if key and prev and key==prev[0] and t-prev[1]<=1.5/hz:
            if not active or active['map']!=key:
                active = dict(map=key, first=prev[1], last=t, samples=[])
                episodes.append(active)
            active['last'] = t
            candidates = list(prev[2])
            for h in hits:
                possible = [b for b in candidates if compatible(h,b,t-prev[1])]
                if possible:
                    other = min(possible,key=lambda b:math.dist(h['foot'],b['foot']))
                    candidates.remove(other)
                    accepted.append(h)
            if accepted:
                active['samples'].append(dict(t=round(t,6), boxes=[[h['species']] for h in accepted],
                                              xywh=[h['xywh'] for h in accepted], xz=m['xz'],
                                              scores=[h['score'] for h in accepted]))
        if log:
            log.write(json.dumps(dict(t=t, map=m, hits=detected),
                                 default=lambda n:n.item())+'\n')
        if listener and listener(epoch,t,m,episodes):
            break
        prev = key, t, hits
    if not sample:
        raise ValueError('no samples from requested segment')
    return dict(kind='proposals', start=start, last=t, samples=sample,
                wall=time.perf_counter()-begin, episodes=episodes)
