"""Runtime extraction from the supplied JPN NDS, without persistent assets."""
import base64, collections, math, pathlib, struct, subprocess, json
import numpy as np

def u16(b,i): return struct.unpack_from('<H',b,i)[0]
def u32(b,i): return struct.unpack_from('<I',b,i)[0]
def nitro(b):
    f,fl,a,al=struct.unpack_from('<4I',b,0x40); t=b[f:f+fl]; out={}
    def walk(i,p):
        o,j,_=struct.unpack_from('<IHH',t,(i&4095)*8)
        while t[o]:
            n=t[o];o+=1;name=t[o:o+(n&127)].decode('ascii');o+=n&127
            if n&128:k=u16(t,o);o+=2;walk(k,p+name+'/')
            else:y,z=struct.unpack_from('<II',b,a+j*8);j+=1;out[p+name]=(y,z)
    walk(0xf000,'');return out

def narc(b):
    assert b[:4]==b'NARC';p=16;blocks={}
    while p<len(b):
        n=u32(b,p+4);assert n>=8 and p+n<=len(b);blocks[b[p:p+4]]=b[p+8:p+n];p+=n
    fat,fnt,data=(blocks[k] for k in (b'BTAF',b'BTNF',b'GMIF'));out=[]
    def walk(i,p):
        o,j,_=struct.unpack_from('<IHH',fnt,(i&4095)*8)
        while fnt[o] not in (0,255):
            n=fnt[o];o+=1;name=fnt[o:o+(n&127)].decode('ascii');o+=n&127
            if n&128:k=u16(fnt,o);o+=2;walk(k,p+name+'/')
            else:y,z=struct.unpack_from('<II',fat,4+j*8);j+=1;out.append((p+name,data[y:z]))
    walk(0xf000,'');return out

def lz(b):
    assert b[0]==16;n=int.from_bytes(b[1:4],'little');o=4;r=bytearray()
    while len(r)<n:
        f=b[o];o+=1
        for k in range(8):
            if len(r)>=n:break
            if f&(128>>k):
                a,c=b[o:o+2];o+=2
                for _ in range((a>>4)+3):r.append(r[-(((a&15)<<8|c)+1)])
            else:r.append(b[o]);o+=1
    assert len(r)==n;return bytes(r)

def script(b):
    n,d,dl,_=struct.unpack_from('<4I',b);assert 16<=d<=len(b) and d+dl<=len(b);o=16
    for k in range(n):
        op=u16(b,o);c=b[o+2];q=o+((3+(c+3)//4+3)&~3);a=[]
        for i in range(c):
            t=(b[o+3+i//4]>>(2*(i%4)))&3;v=struct.unpack_from('<i',b,q+4*i)[0]
            if t==0:v=(b[d+v:b.index(0,d+v,d+dl)].decode('cp932',errors='backslashreplace') if v>=0 else '' if v==-1 else None)
            elif t==2:v=struct.unpack_from('<f',b,q+4*i)[0]
            else:assert t==1
            a.append(v)
        yield op,a;o=q+c*4

def obg(b):
    w,h,mode=b[:3];n=u32(b,4);assert mode==0
    pal=np.frombuffer(b[8:40],'<u2');p=np.stack([(pal>>(5*i))&31 for i in range(3)],-1);p=((p<<3)|(p>>2)).astype('uint8')
    a=np.frombuffer(b[40:40+n*32],np.uint8).reshape(n,8,4);tiles=np.stack([a&15,a>>4],-1).reshape(n,8,8)
    tilemap=np.frombuffer(b[40+n*32:],'<u2').reshape(h,w);out=np.zeros((h*8,w*8,3),np.uint8)
    for y in range(h):
        for x in range(w):
            v=int(tilemap[y,x]);t=tiles[v&1023];t=t[:,::-1] if v&1024 else t;t=t[::-1] if v&2048 else t;out[y*8:y*8+8,x*8:x*8+8]=p[t]
    return out

def blz(b):
    tail=u32(b,len(b)-8);length=tail&0xffffff;header=tail>>24;extra=u32(b,len(b)-4)
    assert 8<=header<=11 and 0<length<=len(b) and extra>0
    start=len(b)-length;src=len(b)-header;dst=len(b)+extra;out=bytearray(b)+bytearray(extra)
    while dst>start:
        src-=1;flag=out[src]
        for i in range(8):
            if dst<=start:break
            if flag&(128>>i):
                src-=1;a=out[src];src-=1;c=out[src];count=(a>>4)+3;dist=((a&15)<<8|c)+3
                for _ in range(count):dst-=1;out[dst]=out[dst+dist]
            else:src-=1;dst-=1;out[dst]=out[src]
    assert dst==start;return out

def fixed(v):return int(np.float32(v)*4096)

class Assets:
    def __init__(self,path):
        rom=pathlib.Path(path).read_bytes();fs=nitro(rom)
        def get(p):a,b=fs[p];return rom[a:b]
        self.maps=[dict(id=a[0],key=a[4],name=a[2]) for op,a in script(get('data/map/maplist9.bin')) if op==103 and a[0]]
        self.names={m['key']:m['name'] for m in self.maps};self.ids={m['id']:m['key'] for m in self.maps}
        self.entries=collections.defaultdict(list)
        for p in fs:
            if not p.startswith('data/map/') or not p.endswith(('.ambl','.amdj')):continue
            for name,b in narc(get(p)):
                if not name.endswith(('.bmbl','.bpos')):continue
                for op,a in script(lz(b) if b[0]==16 else b):
                    if op not in (105,114):continue
                    v=a[6+(op==114):];key=v[1] if isinstance(v[1],str) else self.ids.get(v[1]);self.entries[key].append(dict(source=pathlib.Path(p).stem,raw=[fixed(v[i]) for i in (4,5,6)],facing=fixed(v[7]),kind='warp'))
        for path,di,pi in [('data/map/looladata.bin',4,6),('data/map/riremito.bin',2,4)]:
            for op,a in script(get(path)):
                if op!=(103 if di==4 else 102) or not a[di]:continue
                key=self.ids.get(a[di]);self.entries[key].append(dict(source=path,raw=[fixed(v) for v in a[pi:pi+3]],facing=None,kind='special'))
        raw=get('data/pack_lv5/minimap.gp2');bridge=pathlib.Path(__file__).with_name('gp2_bridge.cjs')
        members={k:base64.b64decode(v) for k,v in json.loads(subprocess.check_output(['node',str(bridge)],input=raw))}
        self.images={pathlib.Path(k).stem:obg(v) for k,v in members.items() if k.endswith('.obg')};self.configs={};self.by_image=collections.defaultdict(list)
        for p,b in members.items():
            if not p.endswith('.bmmp'):continue
            key=pathlib.Path(p).stem;ins=list(script(b));one={op:a for op,a in ins};scale=fixed(one[105][0]);off=one[100];mode=one.get(109,[None])[0];layers={a[0]:a[1] for op,a in ins if op==102}
            for op,a in ins:
                if op!=104:continue
                layer,img,x,z=a; cfg=dict(key=key,image=layers[img],origin=[-8*(off[0]+x),-8*(off[1]+z)],scale=scale,mode=mode)
                self.configs[key]=cfg;self.by_image[cfg['image']].append(cfg)
        o,_,base,n=struct.unpack_from('<4I',rom,0x20);assert base==0x02000000;arm=blz(rom[o:o+n])
        self.sincos=np.frombuffer(arm[0xe955c:0xed55c],'<i2').reshape(4096,2).copy();self.atan=np.frombuffer(arm[0xed55c:0xed55c+258],'<i2').copy();self.dpad=struct.unpack_from('<8i',arm,0xe8150)
        assert self.sincos[0].tolist()==[0,4096] and self.dpad[:4]==(12868,0,19302,6434) and self.atan[-1]==3217
        self.arrow_sprites={k:get(k) for k in fs if k.startswith('data/ani/arrow') and k.endswith('.spr')}
        # Four-bit sprite palette: 22-byte header + (w*h)/2 + palette count.
        sprite=self.arrow_sprites['data/ani/arrow1.spr'];w,h=struct.unpack_from('<HH',sprite,4);p=22+w*h//2+4
        self.arrow_palette=np.array([[(c>>(5*i))&31 for i in range(3)] for c in struct.unpack_from('<16H',sprite,p)],np.uint8)