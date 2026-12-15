"""ROM-only geometric silhouette probe (bind pose, opaque triangles).

NSBMD dictionary and SBC format cross-checked against the pinned upstream
monster-geometry.mjs. Unsupported commands raise, never silently guessed.
This is NOT the animation/alpha-accurate production teacher renderer.
"""
from rom.rom_assets import nitro,narc,lz,script,u16,u32
import pathlib,struct,subprocess,base64,json,sys
import numpy as np
import cv2

def s16(b,p):return struct.unpack_from('<h',b,p)[0]
def s32(b,p):return struct.unpack_from('<i',b,p)[0]
def fx(b,p):return s32(b,p)/4096
def dic(b,p,size=4):
    n=b[p+1]; q=p+16+4*n
    assert b[p]==0 and u16(b,q-4)==size
    return [(b[q+n*size+i*16:q+n*size+(i+1)*16].split(b'\0')[0].decode('latin1'),q+i*size) for i in range(n)]
def obj(b,p):
    fl=u16(b,p);m0=s16(b,p+2)/4096;p+=4;M=np.eye(4)
    if not fl&1:M[:3,3]=[fx(b,p+i*4) for i in range(3)];p+=12
    if fl&8:
        a,c=s16(b,p)/4096,s16(b,p+2)/4096;p+=4;sel=fl>>4&15;neg=fl>>8&15;o=-1 if neg&1 else 1;d=-c if neg&2 else c;e=-a if neg&4 else a
        choices=[[o,0,0,0,a,c,0,d,e],[0,o,0,a,0,c,d,0,e],[0,0,o,a,c,0,d,e,0],[0,a,c,o,0,0,0,d,e],[a,0,c,0,o,0,d,0,e],[a,c,0,0,0,o,d,e,0],[0,a,c,0,d,e,o,0,0],[a,0,c,d,0,e,0,o,0],[a,c,0,d,e,0,0,0,o]]
        M[:3,:3]=np.array(choices[sel]).reshape(3,3).T
    elif not fl&2:
        M[:3,:3]=np.array([m0]+[s16(b,p+i*2)/4096 for i in range(8)]).reshape(3,3).T;p+=16
    if not fl&4:M[:3,:3]*=np.array([fx(b,p+i*4) for i in range(3)])
    return M

def signed(x,n):return (x^(1<<(n-1)))-(1<<(n-1))
ARG={0x00:0,0x10:1,0x11:0,0x12:1,0x13:1,0x14:1,0x15:0,0x16:16,0x17:12,0x18:16,0x19:12,0x1a:9,0x1b:3,0x1c:3,0x20:1,0x21:1,0x22:1,0x23:2,0x24:1,0x25:1,0x26:1,0x27:1,0x28:1,0x29:1,0x2a:1,0x2b:1,0x30:1,0x31:1,0x32:1,0x33:1,0x34:32,0x40:1,0x41:0,0x50:1,0x60:1,0x70:3,0x71:2,0x72:1}
def gx(b,M,stack):
    p=0;v=np.zeros(3);vertices=[];tris=[];mode=None;start=0;uv=np.zeros(2);uvs=[];norm=np.array([0.,1.,0.]);norms=[];col=np.ones(3);cols=[];has_normal=False;normal_flags=[]
    def finish():
        n=len(vertices)-start
        if mode==0:tris.extend([tuple(range(i,i+3)) for i in range(start,len(vertices)-2,3)])
        elif mode==1:
            for i in range(start,len(vertices)-3,4):tris.extend([(i,i+1,i+2),(i,i+2,i+3)])
        elif mode==2:tris.extend([(i,i+1,i+2) if (i-start)%2==0 else (i+1,i,i+2) for i in range(start,len(vertices)-2)])
        elif mode==3:
            for i in range(start,len(vertices)-3,2):tris.extend([(i,i+1,i+3),(i,i+3,i+2)])
    while p<len(b):
        ops=b[p:p+4];p+=4
        for op in ops:
            n=ARG[op];a=struct.unpack_from('<'+'I'*n,b,p);p+=4*n
            if op==0x14:M=stack[a[0]&31].copy()
            elif op==0x13:stack[a[0]&31]=M.copy()
            elif op==0x1b:M=M@np.diag([signed(x,32)/4096 for x in a]+[1])
            elif op==0x1c:
                T=np.eye(4);T[:3,3]=[signed(x,32)/4096 for x in a];M=M@T
            elif op==0x40:
                if mode is not None:finish()
                mode=a[0]&3;start=len(vertices)
            elif op==0x41:
                if mode is not None:finish()
                mode=None
            elif op==0x22:uv=np.array([signed(a[0]&65535,16),signed(a[0]>>16,16)])/16
            elif op==0x20:col=np.array([(a[0]>>j)&31 for j in (0,5,10)])/31.;has_normal=False
            elif op==0x21:
                norm=np.array([signed(a[0]>>j&1023,10) for j in (0,10,20)])/512.;norm=M[:3,:3]@norm;norm/=max(1e-10,np.linalg.norm(norm));has_normal=True
            elif 0x23<=op<=0x28:
                x=a[0]
                if op==0x23:v=np.array([signed(x&65535,16),signed(x>>16,16),signed(a[1]&65535,16)])/4096
                elif op==0x24:v=np.array([signed(x>>i&1023,10) for i in (0,10,20)])/64
                elif op in (0x25,0x26,0x27):
                    i,j={0x25:(0,1),0x26:(0,2),0x27:(1,2)}[op];v[i]=signed(x&65535,16)/4096;v[j]=signed(x>>16,16)/4096
                else:v+=np.array([signed(x>>i&1023,10) for i in (0,10,20)])/4096
                vertices.append((M@np.r_[v,1])[:3])
                uvs.append(uv.copy())
                norms.append(norm.copy());cols.append(col.copy());normal_flags.append(has_normal)
            elif op in (0,0x20,0x21,0x22,0x29,0x2a,0x2b):pass
            else:raise ValueError('unsupported GX '+hex(op))
    if mode is not None:finish()
    return np.array(vertices),np.array(tris,dtype=int),M,np.array(uvs),np.array(norms),np.array(cols),np.array(normal_flags)

def model(b,pose=None):
    section=next(u32(b,16+i*4) for i in range(u16(b,14)) if b[u32(b,16+i*4):u32(b,16+i*4)+4]==b'MDL0')
    m=section+u32(b,dic(b,section+8)[0][1]); start=m+u32(b,m+4); mat=m+u32(b,m+8); piece=m+u32(b,m+12); inv=m+u32(b,m+16);end=m+u32(b,m)
    objects=[obj(b,m+64+u32(b,p)) for _,p in dic(b,m+64)];pieces=[]
    if pose is not None:
        assert len(pose)>=len(objects);objects=pose[:len(objects)]
    for _,p in dic(b,piece):
        q=piece+u32(b,p);a=q+u32(b,q+8);pieces.append(b[a:a+u32(b,q+12)])
    inverse=[]
    for i in range(min(len(objects),(end-inv)//84)):
        M=np.eye(4);M[:3,:]=np.array([fx(b,inv+i*84+j*4) for j in range(12)]).reshape(4,3).T;inverse.append(M)
    M=np.eye(4);stack={};p=start;V=[];T=[];billboard=False;U=[];MI=[];material=0;N=[];C=[];NF=[]
    def take(n):
        nonlocal p
        a=b[p:p+n];p+=n;return a
    while p<mat:
        op=take(1)[0]
        if op==0:continue
        if op==1:break
        if op==2:take(2)
        elif op==3:M=stack[take(1)[0]].copy()
        elif op in (4,0x24,0x44):material=take(1)[0]
        elif op in (6,0x26,0x46,0x66):
            a=take({6:3,0x26:4,0x46:4,0x66:5}[op]);assert a[2]==0
            if op in (0x46,0x66):M=stack[a[-1]].copy()
            M=M@objects[a[0]]
            if op in (0x26,0x66):stack[a[3]]=M.copy()
        elif op in (7,8,0x27,0x28,0x47,0x48,0x67,0x68):
            billboard=True;flags=op>>5;a=take(1+bool(flags&1)+bool(flags&2))
            if flags&2:M=stack[a[-1]].copy()
            if flags&1:stack[a[1]]=M.copy()
        elif op==9:
            slot,n=take(2);a=take(n*3);M=sum((stack[s]@inverse[i])*(w/256) for s,i,w in zip(a[::3],a[1::3],a[2::3]));stack[slot]=M.copy()
        elif op in (0xb,0x2b):M=M@np.diag([fx(b,m+(28 if op==0xb else 32))]*3+[1])
        elif op==5:
            v,t,M,uv,nn,cc,nf=gx(pieces[take(1)[0]],M.copy(),stack);T.extend(t+len(V));V.extend(v);U.extend(uv);MI.extend([material]*len(t));N.extend(nn);C.extend(cc);NF.extend(nf)
        else:raise ValueError('unsupported SBC '+hex(op))
    return np.array(V),np.array(T),billboard,np.array(U),np.array(MI),np.array(N),np.array(C),np.array(NF)

def animation(b,frame):
    """Stored even frames only; no unsupported interpolation or fallback."""
    sec=u32(b,16);base=sec+u32(b,dic(b,sec+8)[0][1]);n=u16(b,base+4);count=u16(b,base+6);assert 0<=frame<n and frame%2==0
    pivot=base+u32(b,base+12);basis=base+u32(b,base+16)
    def rot(ref):
        if ref&32768:
            p=pivot+(ref&32767)*6;flags=u16(b,p);a,c=s16(b,p+2)/4096,s16(b,p+4)/4096;sel=flags&15;neg=flags>>4&15;o=-1 if neg&1 else 1;d=-c if neg&2 else c;e=-a if neg&4 else a
            choices=[[o,0,0,0,a,c,0,d,e],[0,o,0,a,0,c,d,0,e],[0,0,o,a,c,0,d,e,0],[0,a,c,o,0,0,0,d,e],[a,0,c,0,o,0,d,0,e],[a,c,0,0,0,o,d,e,0],[0,a,c,0,d,e,o,0,0],[a,0,c,d,0,e,0,o,0],[a,c,0,d,e,0,0,0,o]]
            return np.array(choices[sel]).reshape(3,3).T
        p=basis+ref*10;raw=[u16(b,p+2*i) for i in range(5)];raw=[raw[4]]+raw[:4];o=[x>>3 for x in raw];v=0
        for x in raw:v=(v<<3)|(x&7)
        f=lambda x:signed(x&8191,13)/4096;a=np.array([f(o[1]),f(o[2]),f(o[3])]);c=np.array([f(o[4]),f(o[0]),f(v)]);return np.stack([a,c,np.cross(a,c)],axis=1)
    def curve(p,scale=False,rotation=False):
        word=u32(b,p);start=word&65535;end=word>>16&4095;rate=word>>30;width=word>>28&3;off=base+u32(b,p+4)
        assert start==0 and ((rate==0 and end==n) or (rate==1 and end==(n-1)&~1)) and width<=2,(start,end,rate,width,n)
        i=frame if rate==0 else frame//2
        if rotation:return rot(u16(b,off+i*2))
        size=4 if width==0 else 2;return (s32 if size==4 else s16)(b,off+i*size*(2 if scale else 1))/4096
    out=[]
    for i in range(count):
        p=base+u16(b,base+20+i*2);flags=u16(b,p);assert b[p+3]==i;p+=4;M=np.eye(4);T=np.zeros(3);S=np.ones(3);R=np.eye(3)
        if not flags&1:
            assert not flags&(4|0x80|0x400)
            if not flags&6:
                for j in range(3):
                    const=bool(flags&(8<<j));T[j]=fx(b,p) if const else curve(p);p+=4 if const else 8
            if not flags&0xc0:
                const=bool(flags&0x100);R=rot(u16(b,p)) if const else curve(p,rotation=True);p+=4 if const else 8
            if not flags&0x600:
                for j in range(3):
                    const=bool(flags&(0x800<<j));S[j]=fx(b,p) if const else curve(p,scale=True);p+=8
        M[:3,:3]=R*S;M[:3,3]=T;out.append(M)
    return out

def extract(rom,species,animated=False):
    b=pathlib.Path(rom).read_bytes();fs=nitro(b)
    def get(p):a,z=fs[p];return b[a:z]
    nat=get('data/prm/mons_data2.nat');n=u32(nat,0)&4095;pool=4+n*20;catalog={}
    for i in range(n):
        p=4+20*i;name,stem,id,w,h=struct.unpack_from('<iihhh',nat,p)
        if id in species and stem>=0:catalog[id]=(nat[pool+stem:nat.index(0,pool+stem)].decode('ascii'),nat[pool+name:nat.index(0,pool+name)].decode('cp932'))
    raw=get('data/pack_lv5/enemy.gp2');members={k:base64.b64decode(v) for k,v in json.loads(subprocess.check_output(['node',str(pathlib.Path(__file__).parent.parent.joinpath('gp2_bridge.cjs'))],input=raw))}
    for id,(stem,name) in catalog.items():
        k=stem+'_f';outer=dict(narc(members[k+'.mon']));inner=dict(narc(lz(outer[k+'.cchr'])));bmd=inner[k+'.nsbmd'];v,t,billboard,uv,mi,*_=model(bmd);yield id,name,k,v,t,billboard,'bind',uv,mi,bmd
        if animated:
            for motion in ('stand','run','appear'):
                a=inner[motion+'.nsbca'];sec=u32(a,16);base=sec+u32(a,dic(a,sec+8)[0][1]);n=u16(a,base+4)
                for frame in sorted({0,(n//3)//2*2,(2*n//3)//2*2}):
                    try:v,t,billboard,uv,mi,*_=model(bmd,animation(a,frame));yield id,name,k,v,t,billboard,f'{motion}{frame}',uv,mi,bmd
                    except (AssertionError,KeyError,ValueError) as ex:print('unsupported animation',id,motion,frame,repr(ex),file=sys.stderr)

def mask(v,t,yaw,pitch,size=64):
    co,si=np.cos(yaw),np.sin(yaw);c,s=np.cos(pitch),np.sin(pitch)
    x=v[:,0]*co-v[:,2]*si;z=v[:,0]*si+v[:,2]*co;y=-(v[:,1]*c-z*s);p=np.stack([x,y],-1);p-=p.min(0);p*=((size-4)/max(p.max(0)));p+=2
    a=np.zeros((size,size),np.uint8)
    for tri in t:cv2.fillConvexPoly(a,np.round(p[tri]).astype(np.int32),255)
    xx,yy,w,h=cv2.boundingRect(a);return a[yy:yy+h,xx:xx+w]

def map_species(rom,map_id):
    b=pathlib.Path(rom).read_bytes();fs=nitro(b);a,z=fs['data/prm/encfld.bin'];m=None;tables={};selected=set()
    for op,v in script(b[a:z]):
        if op==105:m=v[0]
        elif op==104:t=v[0]
        elif op==103 and m==map_id:
            species=v[0]&4095;weight=(v[0]&32767)>>12
            if weight>0:tables.setdefault(t,set()).add(species);selected.add(species)
    return selected,{k:sorted(v) for k,v in tables.items()}

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('rom');ap.add_argument('out',type=pathlib.Path);ap.add_argument('--map-id',type=int,default=20001);ap.add_argument('--animated',action='store_true');args=ap.parse_args()
    rom,out=args.rom,args.out;out.mkdir(exist_ok=True);meta=[]
    selected,tables=map_species(rom,args.map_id)
    print('ROM map and encounter tables',args.map_id,tables,flush=True)
    for id,name,k,v,t,billboard,pose,uv,mi,bmd in extract(rom,selected,args.animated):
        print(id,name,k,len(v),len(t),billboard,pose,flush=True);meta.append(dict(id=id,name=name,model=k,vertices=len(v),triangles=len(t),billboard_approximation=billboard,pose=pose))
        for a in range(16):
            for pitch in (25,35,45):cv2.imwrite(str(out/f'{id}-{a}-{pitch}.png' if pose=='bind' else out/f'{id}-{a}-{pitch}-{pose}.png'),mask(v,t,a*np.pi/8,np.deg2rad(pitch)))
    (out/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')