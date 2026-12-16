"""C++ field back end. Build native/CMakeLists.txt and set DQ9_FIELD_LIB."""
from ctypes import (CDLL,CFUNCTYPE,POINTER,Structure,c_int32,c_uint16,c_uint64,
                    c_double,c_void_p,string_at)
from pathlib import Path
import os

import numpy as np

from burst import Birth
from rolling import Actor, Field


def layout(name,*fields):
    return type(name,(Structure,),{'_fields_':list(fields)})


I,U=c_int32,c_uint64
V=layout('Vec',('x',I),('h',I),('z',I))
N=layout('Node',('p',V),*((n,I) for n in ('attr','flags','begin','end')))
G=layout('Group',*((n,I) for n in ('id','tod','attr','delay')))
D=layout('MaskDef',*((n,I) for n in ('group','species','level','mode','low')))
T=layout('Step',('p',V),*((n,I) for n in ('yaw','truth','eff','ticks','extra','begin','end','home','party_begin','party_end')))
R=layout('Region',*((n,c_double) for n in ('x0','x1','z0','z1')))
B=layout('Box',*((n,I) for n in ('begin','end','region_begin','region_end')))
F=layout('Frame',('begin',I),('end',I))
A=layout('Actor',('pos',V),('birth_pos',V),('goal',V),*((n,I) for n in (
    'slot','node','birth_node','group','draw','born','yaw','aim','state','previous',
    'entered','detect','blocked','ready','speed')))
Cb=CFUNCTYPE(None,I,I,POINTER(A),I,POINTER(U),I,I)


def loader():
    library=os.environ.get('DQ9_FIELD_LIB')
    if not library or not Path(library).is_file():
        raise RuntimeError('build native/ first; set DQ9_FIELD_LIB to the shared library')
    lib=CDLL(library)
    if not hasattr(lib,"v7_abi") or lib.v7_abi()!=4:
        raise RuntimeError("rebuild native field library (expected ABI 4)")
    lib.v7_field.argtypes=(POINTER(N),I,POINTER(I),I,POINTER(G),I,POINTER(I),
                           POINTER(I),POINTER(c_uint16),I,POINTER(D),I,POINTER(U),I,POINTER(V),I)
    lib.v7_field.restype=c_void_p
    lib.v7_release.argtypes=(c_void_p,)
    lib.v7_release.restype=None
    lib.v7_solve.argtypes=(c_void_p,POINTER(T),I,I,POINTER(F),POINTER(B),POINTER(R),
                          POINTER(I),POINTER(V),POINTER(U),I,Cb,POINTER(I))
    lib.v7_solve.restype=I
    return lib


def array(kind,values):
    return (kind*len(values))(*values)


def bytes_for(bits,words):
    return bits.to_bytes(words*8,'little')


def triple(v):
    return v.x,v.h,v.z


class NativeField:
    def __init__(self,opening,assets,game,key,spec):
        # Read and validate shared JPN rule data once. Physics and branching
        # never call Python, not even when a slot has multiple legal moves.
        f=Field(opening,assets,game,key,spec)
        self.lib=loader()
        self.op=opening
        self.work=self.peak=0
        self.effective=f.effective
        self.ticks=f.ticks
        nodes=[]
        edges=[]
        for node,p in zip(f.geo.nodes,f.geo.points):
            j=len(edges)
            edges.extend(node['adj'])
            nodes.append(N(V(*p),node['attr'],node['flags'],j,len(edges)))
        groups=[G(g['id'],g['tod'],g['attr'],g['delay']) for g in opening.groups]
        defs=[]
        masks=[]
        words=(len(opening.raw)+63)//64
        for g in opening.groups:
            for s in sorted({sp for sp,w in g['entries']}):
                defs.append(D(g['id'],s,0,0,0))
                masks.append(bytes_for(opening.species(g['id'],s),words))
            for rule,bits in f.rules[g['id']].items():
                defs.append(D(g['id'],-1,*rule))
                masks.append(bytes_for(bits,words))
        sine=np.ascontiguousarray(f.geo.trig,dtype=np.int32)
        atan=np.ascontiguousarray(f.motion.atan,dtype=np.int32)
        if sine.size!=8192 or atan.size<129:
            raise ValueError('invalid ROM trig tables')
        faces=[V(*p) for face in f.terrain.faces for p in face] if f.terrain else []
        self.handle=self.lib.v7_field(
            array(N,nodes),len(nodes),array(I,edges),len(edges),array(G,groups),len(groups),
            sine.ctypes.data_as(POINTER(I)),atan.ctypes.data_as(POINTER(I)),
            opening.raw.ctypes.data_as(POINTER(c_uint16)),len(opening.raw),
            array(D,defs),len(defs),(U*(words*len(defs))).from_buffer_copy(b''.join(masks)),
            f.near,array(V,faces),len(faces)//3)
        if not self.handle:
            raise RuntimeError('C++ engine allocation failed')

    def __del__(self):
        if getattr(self,'handle',None):
            self.lib.v7_release(self.handle)

    def solve(self,updates,tod,extra=None):
        if len(updates)>self.op.max_updates:
            raise ValueError('too many updates')
        if not self.op.entries:
            return {}
        st,fs,bs,rs,ids,party=[],[],[],[],[],[]
        for i,step in enumerate(updates):
            dt,p,yaw,obs=step[:4]
            first=len(fs)
            for frame in obs:
                begin=len(bs)
                for species,region in frame:
                    a,r=len(ids),len(rs)
                    ids.extend(species)
                    for x,z in region or ():
                        rs.append(R(*x,*z))
                    bs.append(B(a,len(ids),r,len(rs)))
                fs.append(F(begin,len(bs)))
            ticks=step[4] if len(step)>4 else self.ticks if isinstance(self.ticks,int) else self.ticks[i%len(self.ticks)]
            eff=step[5] if len(step)>5 else dt if self.effective is None else self.effective[i%len(self.effective)]
            home=step[6] if len(step)>6 else -1
            if not -1<=home<len(self.op.geo.nodes) or not 0<=eff<=1000:
                raise ValueError('invalid working node or effective clock')
            base=len(party)
            if len(step)>7:
                if len(step[7])>3:raise ValueError('unsupported party size')
                party.extend(V(*p) for p in step[7])
            st.append(T(V(*p),yaw,dt,eff,ticks,(extra or {}).get(str(i+1),0),first,len(fs),home,base,len(party)))
        words=(self.op.entries.bit_length()+63)//64
        bits=(U*words).from_buffer_copy(bytes_for(self.op.entries,words))
        result={}
        callback_errors=[]
        @Cb
        def receive(wait,y,records,n,support,start,size):
            try:
                actors=[]
                for j in range(n):
                    a=records[j]
                    birth=Birth(a.birth_node,triple(a.birth_pos),a.group,a.draw,a.born)
                    actors.append(Actor(birth,a.slot,a.node,triple(a.pos),a.yaw,a.aim,a.state,
                                       a.previous,a.entered,a.detect,bool(a.blocked),bool(a.ready),
                                       triple(a.goal) if a.state in (2,5) or (a.state==10 and a.previous==2) else (),a.speed))
                key=wait,tuple(actors),y
                b=int.from_bytes(string_at(support,8*size),'little')<<(64*start)
                result[key]=result.get(key,0)|b
            except Exception as e:
                callback_errors.append(e)
        stats=(I*2)()
        if self.lib.v7_solve(self.handle,array(T,st),len(st),tod,
                             array(F,fs),array(B,bs),array(R,rs),array(I,ids),array(V,party),
                             bits,words,receive,stats):
            raise RuntimeError('C++ engine failed')
        if callback_errors:
            raise callback_errors[0]
        self.work+=stats[0]
        self.peak=max(self.peak,stats[1])
        return result
