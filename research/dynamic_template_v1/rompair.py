"""Private JPN ROM teacher; no games/assets are embedded.
Two isolated local replay instances. Only the second is asked to suppress
enemy colour (via its draw-time alpha scale). Correspondence checks do not assume that
writing a visual field leaves logic or frames unchanged.
"""
import argparse,base64,json,struct,subprocess,sys,math
from pathlib import Path
from contextlib import ExitStack
from collections import Counter
from time import perf_counter
import cv2 as cv
import numpy as np
from resources import Game
from lens import project,H

SEED=0x020eee90
OBJECTS=0x020f33d8
ACTIVE=0x020fdaac
KEYS=['Right','Left','Down','Up','Start','Select','B','A','Y','X','L','R']
ZONES={7402,20005,20006}
ROM_CLASS=(3,31,83,108,10,22,51,78,88,145,147,256)
def unpack(kind,b,i=0):return struct.unpack_from('<'+kind,b,i)
def n32(b,i=0):return unpack('I',b,i)[0]
def n16(b,i=0):return unpack('H',b,i)[0]
def xyz(b,i=0):return unpack('3i',b,i)
def fnframe(x):
    raw=x['pixels'] if 'pixels' in x else x['pixelsBase64']
    if isinstance(raw,dict):raw=raw['data']
    if not x['valid']:raise ValueError('no frame')
    return np.frombuffer(base64.b64decode(raw) if isinstance(raw,str) else bytes(raw),np.uint8).reshape(384,256,4)[...,:3][:,:,::-1].copy()

class DS:
    def __init__(self,headless,assets,rom,state):
        self.i=0
        self.last=None
        self.p=subprocess.Popen(['node',str(headless),'--assets',str(assets),'--rom',str(rom),'--state',str(state)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        if not json.loads(self.p.stdout.readline()).get('ok'):raise RuntimeError('replay setup')
    def __enter__(self):return self
    def __exit__(self,*_):
        if self.p.poll() is None:
            self.call('quit');self.p.wait(timeout=25)
    def call(self,command,**kw):
        self.i+=1
        self.p.stdin.write(json.dumps(dict(id=self.i,command=command,**kw),separators=(',',':'))+'\n');self.p.stdin.flush()
        while True:
            r=json.loads(self.p.stdout.readline())
            if r.get('id')==self.i:
                if not r.get('ok'):raise ValueError(f'{command}: {r}')
                return r['result']
    def mem(self,address,length):
        return bytes(self.call('memory',address=address,cpu=9,length=length)['bytes'])
    def wd(self,address,value,size=4):
        self.call('write-memory',address=address,cpu=9,value=value,size=size)
    def apply(self,cmd):
        if cmd!=self.last:
            keys,xy=cmd
            self.call('set-input',buttons=keys,**({'touch':xy} if xy else {}))
            self.last=cmd
    def step(self,n=1,render=False):
        r=self.call('step',frames=n,render=render)
        if r['frames']!=n:raise ValueError(r)
    def read(self):
        g=self.mem(OBJECTS,0x3e0)
        i=n32(g,0x3ac)
        if i>=0x70:return dict(map=None,slots=[])
        lead=self.mem(n32(g,8+4*i),0xc4)
        k=n16(lead,6)
        home=xyz(lead,0x44)
        info=self.mem(n32(g,0x3b0),0x16c)
        a=self.mem(ACTIVE,4*0x314)
        ptr=next((j for j in range(0,len(a),0x314) if n16(a,j)==k),None)
        slots=[]
        if ptr is not None:
            bank=a[ptr+2]&3
            for j in range(12):
                p=n32(g,8+4*(j+0x70+12*bank))
                if not p:continue
                mob=self.mem(p,0x16c)
                sid=n16(mob,2);flags=n32(mob,0x6c)
                if sid in ROM_CLASS and not flags&1:
                    slots.append(dict(slot=j,species=sid,raw=xyz(mob,0x44),state=n32(mob,0x130),node=n16(mob,0xb8),
                                      target_node=n16(mob,0x164),yaw=n32(mob,0x54),flags=flags,alpha=mob[0x41],
                                      ptr=p,alpha0=mob[0x40]>>3,scale=n16(mob,0xa0)))
        return dict(map=k,xyz=home,slots=slots,seed=n32(self.mem(SEED,4)),
                    home=n16(lead,0xb8),yaw=n32(lead,0x54),focus=xyz(info,0x12c),viewed=xyz(info,0x120),
                    orbit=xyz(info,0x70),look=xyz(info,0x10),eye=xyz(info,4),lens=xyz(info,0x5c))
    def pixels(self):return fnframe(self.call('capture-frame'))

def sig(ref):
    if ref['map'] not in ZONES:return ref.get('map'),ref.get('seed'),ref.get('xyz')
    mobs=[tuple(a[k]for k in ('slot','species','raw','state','node','target_node','yaw'))for a in ref['slots']]
    return (ref['map'],ref['seed'],ref['xyz'],ref['focus'],ref['viewed'],mobs)

def movie_buttons(movie):
    for line in movie.read_text().splitlines():
        if not line.startswith('|0|'):continue
        s=line.split('|')[2]
        x,y,on=map(int,s[13:].split()[:3])
        yield tuple(v for j,v in enumerate(KEYS)if s[j]not in ' .'),(x,y)if on else None

def scan(args):
    rom=args.rom;Game(rom)
    keys=list(movie_buttons(args.movie))
    i0=args.first+args.skip
    seeds={args.seed}if args.seed is not None else set()
    if args.save_hidden and (not args.twin or args.no_hide):raise ValueError('hidden images need enemy-alpha suppression')
    if args.period!=4 or args.sync and args.sync%args.period:raise ValueError("QA alignment expects 4F capture cadence")
    if not 0<=args.first<=i0<i0+args.frames<=len(keys):raise ValueError('bad frame window')
    counts=Counter();started=perf_counter()
    args.out.mkdir(exist_ok=False,parents=True)
    cv.setNumThreads(1)
    with ExitStack()as stack:
        a=stack.enter_context(DS(args.headless,args.assets,rom,args.state))
        b=(stack.enter_context(DS(args.headless,args.assets,rom,args.state)) if args.twin else None)
        side=[a]+([b]if b else [])
        rows=stack.enter_context((args.out/'oracle.jsonl').open('w',encoding='utf-8'))
        avi=cv.VideoWriter(str(args.out/'footage.avi'),cv.VideoWriter_fourcc(*'FFV1'),59.8261/args.period,(256,384))
        masks=(cv.VideoWriter(str(args.out/'masks.avi'),cv.VideoWriter_fourcc(*'FFV1'),59.8261/args.period,(256,192),False) if b else None)
        if not avi.isOpened() or (masks and not masks.isOpened()):raise RuntimeError('FFV1 encoder unavailable')
        hidden=(cv.VideoWriter(str(args.out/'hidden.avi'),cv.VideoWriter_fourcc(*'FFV1'),59.8261/args.period,(256,192)) if args.save_hidden else None)
        if hidden is not None:
            if not hidden.isOpened():raise RuntimeError('FFV1 hidden encoder unavailable')
            stack.callback(hidden.release)
        stack.callback(avi.release)
        if masks:stack.callback(masks.release)
        for ds in side:
            for j in range(args.first,i0):
                ds.apply(keys[j]);ds.step()
            if seeds:ds.wd(SEED,args.seed)
        previous=[d.read()for d in side]
        print(json.dumps(dict(previous[0],frame=0)),file=rows)
        bridge=args.out.resolve()/'pair-sync.dst'
        for i in range(1,args.frames+1):
            if b and args.sync and (i-1)%args.sync==0:
                a.call('reference-snapshot',path=str(bridge))
                b.call('load-state',path=str(bridge))
                # The loader resets key state. Do not carry stale input.
                b.last=None
                previous[1]=b.read()
                if sig(previous[0])!=sig(previous[1]):raise ValueError('snapshot does not restore logic')
            j=i0+i-1
            cmd=keys[j] if args.idle is None or i<args.idle else ((),None)
            for ds in side:ds.apply(cmd)
            # For paired teacher, change only the draw-time scale of the same
            # actors. Verify logic equivalence rather than assuming it.
            saved=[]
            if b and not args.no_hide:
                for h in previous[1]['slots']:
                    if args.alpha_mode=='own':
                        saved.append((h['ptr']+0x41,h['alpha'],1))
                        b.wd(h['ptr']+0x41,h['alpha']&0xe0,1)
                    else:
                        saved.append((h['ptr']+0xa0,h['scale'],2))
                        b.wd(h['ptr']+0xa0,0,2)
            # Render every emulated frame: earlier graphics can affect the frame
            # we export. Do not change that clock when toggling the teachers.
            for ds in side:ds.step(render=True)
            twin=b.pixels() if b and i%args.period==0 else None
            if b:
                for addr,v,width in saved:b.wd(addr,v,width)
            previous=[d.read()for d in side]
            truth=previous[0]
            coherent=not b or sig(truth)==sig(previous[1])
            truth=dict(truth,frame=i,logic_agrees=coherent)
            if not coherent and counts['logic_diff']<5:
                truth['mismatch_fields']=[k for k,x,y in zip(('map','seed','xyz','focus','viewed','slots'),sig(previous[0]),sig(previous[1]))if x!=y]
            if i%args.period==0:
                frame=a.pixels()
                avi.write(frame)
                counts['samples']+=1
                if not coherent:counts['logic_diff']+=1
                if masks:
                    mask=np.zeros((192,256),np.uint8)
                    warmup=args.sync and (i-1)%args.sync<4
                    if warmup:truth['restore_warmup']=True;counts['warmup_skipped']+=1
                    if coherent and not warmup:
                        if np.array_equal(twin[:192],frame[:192]):
                            delta=np.max(cv.absdiff(twin[192:],frame[192:]),axis=2)
                            mask=(delta>=5).astype(np.uint8)*255
                            pixels=int(np.count_nonzero(mask))
                            if pixels>11000:
                                counts['large_diff']+=1
                                mask.fill(0)
                            elif pixels:
                                counts['mask_samples']+=1
                                counts['mask_pixels']+=pixels
                            truth['changed_bottom_pixels']=pixels
                        else:
                            truth['top_mismatch']=True;counts['top_diff']+=1
                    masks.write(mask)
                if hidden:hidden.write(twin[192:])
            print(json.dumps(truth,separators=(',',':')),file=rows)
            if i%240==0:
                print(i,truth['map'],dict(counts),round(perf_counter()-started,2),flush=True)
    if args.sync and bridge.is_file():bridge.unlink()
    print(dict(samples=dict(counts),wall_s=round(perf_counter()-started,2)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for s in ('rom','headless','assets','state','movie','out'):p.add_argument(s,type=Path)
    p.add_argument('--first',type=int,required=True)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--frames',type=int,required=True)
    p.add_argument('--seed',type=lambda x:int(x,0))
    p.add_argument('--period',type=int,default=4)
    p.add_argument('--idle',type=int)
    p.add_argument('--twin',action='store_true')
    p.add_argument('--sync',type=int,default=0,help='resync the second replay from a local private snapshot each N frames')
    p.add_argument('--save-hidden',action='store_true',help='private same-film negative examples')
    p.add_argument('--no-hide',action='store_true')
    p.add_argument('--alpha-mode',default='scale',choices=['own','scale'])
    scan(p.parse_args())
