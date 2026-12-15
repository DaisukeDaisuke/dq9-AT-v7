"""Compact certificate of the minimum counts for direct inspection.

No screenshots or private paths are sent anywhere. Keep the output local.
"""
from collections import Counter
import json
from pathlib import Path
import argparse
import cv2
import numpy as np

from observe import screens


def witnesses(episode):
    """One frame maximizing each species' simultaneous count, no new evidence."""
    best = {}
    for i,row in enumerate(episode['samples']):
        if any(len(b)!=1 for b in row['boxes']):
            raise ValueError('ambiguous boxes require reviewing the entire clip')
        for sp,n in Counter(b[0] for b in row['boxes']).items():
            scores = row.get('scores',[0.0]*len(row['boxes']))
            confidence = min(v for b,v in zip(row['boxes'],scores) if b[0]==sp)
            key = n,confidence,-i
            if sp not in best or key>best[sp][0]:
                best[sp] = key,row
    for sp,((n,confidence,_),row) in sorted(best.items()):
        yield sp,n,confidence,row


def export(manifest, observations, destination):
    clips = json.loads(manifest.read_text(encoding='utf8'))
    obs = json.loads(observations.read_text(encoding='utf8'))
    destination.mkdir(exist_ok=False)
    if any(e.get('errors') or e.get('calibration') for e in obs['episodes']):
        raise ValueError('use only for unedited direct detections')
    queue = []
    for i,e in enumerate(obs['episodes']):
        for sp,n,confidence,row in witnesses(e):
            queue.append((row['t'],i,sp,n,confidence,row))
    queue.sort()
    cards = []
    receipt = []
    for c in clips:
        first = c['offset'] + c.get('start',0)
        part = [item for item in queue if first<=item[0]<first+c['seconds']]
        if not part:
            continue
        cap = cv2.VideoCapture(str(manifest.parent/c['file']))
        try:
            for t,i,sp,n,confidence,row in part:
                offset = t-c['offset']
                if not cap.set(cv2.CAP_PROP_POS_MSEC,1000*offset):
                    raise ValueError('cannot seek')
                ok,frame = cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-offset)>.020:
                    raise ValueError(f'cannot verify frame at {t}')
                img = screens(frame)[1].copy()
                label = f"{i}: {obs['episodes'][i]['map']} {sp} x{n} {t:.3f}"
                for b,(x,y,w,h) in zip(row['boxes'],row['xywh'],strict=True):
                    if b[0]==sp:
                        cv2.rectangle(img,(x-2,y-2),(x+w+1,y+h+1),(0,255,255),1)
                tile = np.zeros((216,256,3),np.uint8)
                tile[:192] = img
                cv2.putText(tile,label,(4,210),0,.5,(240,240,240),1,cv2.LINE_AA)
                cards.append(tile)
                receipt.append(dict(episode=i,t=t,species=sp,count=n,score=confidence))
        finally:
            cap.release()
    if len(cards)!=len(queue) or not cards:
        raise ValueError('missing, overlapping or empty evidence')
    for i in range(0,len(cards),16):
        page = cards[i:i+16]
        while len(page)%4:
            page.append(np.zeros_like(page[0]))
        sheet = np.vstack([np.hstack(page[j:j+4]) for j in range(0,len(page),4)])
        if not cv2.imwrite(str(destination/f'page-{i//16+1}.png'),sheet):
            raise IOError('cannot write contact sheet')
    (destination/'index.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['manifest','observations','destination']:
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    export(args.manifest,args.observations,args.destination)
