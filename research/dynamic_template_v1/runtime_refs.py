"""Prepare dynamic NSBMD/NSBTX references from locally supplied material.

Neither the assets nor the approximate references produced by this CLI may
be shipped with the source. Real ROM-rendered A/B frames are the QA teacher.
"""
from argparse import ArgumentParser
from pathlib import Path
import struct
import numpy as np
from rom.renderer.render import materials, raster, model, extract, animation, dic, u16, u32

def blocks(data):
    if len(data)<20:raise ValueError('short Nitro model/texture file')
    n=u16(data,14)
    if n>32 or len(data)<16+4*n:raise ValueError('bad Nitro section directory')
    b={}
    for i in range(n):
        off=u32(data,16+i*4)
        end=off+u32(data,off+4) if 0<=off<=len(data)-8 else 0
        if not end or end>len(data) or end<=off+8:raise ValueError('bad Nitro section size')
        b[data[off:off+4]]=data[off:end]
    return b

def packaged(model_data,texture_data=None):
    """Parse MDL0 from model and optionally replace TEX0 from a runtime NSBTX."""
    m=blocks(model_data)
    if b'MDL0' not in m:raise ValueError('no MDL0')
    tex=(blocks(texture_data)if texture_data is not None else m).get(b'TEX0')
    if tex is None:raise ValueError('a runtime TEX0 is required')
    parts=[m[b'MDL0'],tex]
    body=bytearray();offsets=[]
    for part in parts:
        offsets.append(24+len(body));body.extend(part)
        body.extend(b'\0'*(-len(body)%4))
    # BMD0 Nitro header + a two-entry section offset table.
    return struct.pack('<4sHHIHHII',b'BMD0',0xfeff,2,24+len(body),16,2,*offsets)+body

def individual(sid,m,texture,anims):
    model_data=packaged(m,texture)
    v,t,bill,uv,mi,*_=model(model_data)
    yield sid,str(sid),str(sid),v,t,bill,'bind',uv,mi,model_data
    for label,b in anims:
        sec=u32(b,16);base=sec+u32(b,dic(b,sec+8)[0][1]);n=u16(b,base+4)
        for f in sorted({0,n//6*2,n//3*2}):
            v,t,bill,uv,mi,*_=model(model_data,animation(b,f))
            yield sid,str(sid),str(sid),v,t,bill,f'{label}{f}',uv,mi,model_data

def build(records,step,pitch):
    tex={};images=[];views=[];bounds=[]
    for sid,name,stem,v,t,bill,pose,uv,mi,model_data in records:
        if sid not in tex:tex[sid]=materials(model_data)
        for yaw in range(0,360,step):
            for p in pitch:
                a,b=np.deg2rad([yaw,p])
                im=raster(v,t,uv,mi,tex[sid],a,b,size=80)
                if len(im)==0:continue
                x=v[:,0]*np.cos(a)-v[:,2]*np.sin(a)
                z=v[:,0]*np.sin(a)+v[:,2]*np.cos(a)
                y=z*np.sin(b)-v[:,1]*np.cos(b)
                if min(np.ptp(x),np.ptp(y))<1e-7:continue
                canvas=np.zeros((80,80,4),dtype=np.uint8)
                h,w=im.shape[:2];canvas[:h,:w]=im
                images.append(canvas);views.append(f'{sid}_{pose}_{yaw}_{p}')
                bounds.append((x.min(),y.min(),np.ptp(x),np.ptp(y)))
    if not images:raise ValueError('no runtime view')
    return dict(views=views,bounds=bounds,bgra=np.stack(images))

def main(a):
    if a.rom:
        if a.model or not a.species:raise ValueError('ROM mode requires --species only')
        records=extract(a.rom,set(a.species),not a.bind_only)
    else:
        if not a.model or len(a.species)!=1:raise ValueError('individual mode needs one species association outside the model')
        records=individual(a.species[0],a.model.read_bytes(),a.texture.read_bytes()if a.texture else None,
                           [(p.stem,p.read_bytes())for p in a.animation])
    views=build(records,a.yaw_step,a.pitch)
    with a.out.open('xb')as f:np.savez_compressed(f,**views)
    print(len(views['views']),'dynamic views; keep private')

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('--rom',type=Path);p.add_argument('--model',type=Path)
    p.add_argument('--texture',type=Path);p.add_argument('--animation',type=Path,action='append',default=[])
    p.add_argument('--species',type=int,nargs='+',default=[])
    p.add_argument('--bind-only',action='store_true')
    p.add_argument('--yaw-step',type=int,default=30,choices=(15,30,45,60,90))
    p.add_argument('--pitch',type=int,nargs='+',default=[30,45])
    main(p.parse_args())
