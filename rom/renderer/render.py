"""CPU approximation of upstream texture preview, not native render parity."""
from .extract import *
import argparse

def materials(b):
    sec={b[u32(b,16+i*4):u32(b,16+i*4)+4]:u32(b,16+i*4) for i in range(u16(b,14))}
    m=sec[b'MDL0']+u32(b,dic(b,sec[b'MDL0']+8)[0][1]);mat=m+u32(b,m+8);tex=sec[b'TEX0']
    td=dict(dic(b,tex+u16(b,tex+14),8));pd=dict(dic(b,tex+u32(b,tex+52),4));mats=[]
    for _,p in dic(b,mat+4):
        p=mat+u32(b,p);par=u32(b,p+20);poly=u32(b,p+12);misc=u16(b,p+30);shift=np.zeros(2)
        if (misc&1) and misc&14!=14:shift=np.array([-fx(b,p+44)*u16(b,p+32),fx(b,p+48)*u16(b,p+34)])
        dif=u32(b,p+4);spe=u32(b,p+8)
        mats.append(dict(par=par,alpha=(poly>>16&31)/31,shift=shift,poly=poly,diffuse=dif&32767,ambient=(dif>>16)&32767,emission=(spe>>16)&32767))
    for off,key in [(u16(b,mat),'t'),(u16(b,mat+2),'p')]:
        for name,ptr in dic(b,mat+off):
            for i in range(b[ptr+2]):mats[b[mat+u16(b,ptr)+i]][key]=name
    for a in mats:
        p=td[a['t']];param=u32(b,p);w=8<<(param>>20&7);h=8<<(param>>23&7);fmt=param>>26&7;off=tex+u32(b,tex+20)+(param&65535)*8
        bits={1:8,2:2,3:4,4:8,6:8}[fmt];r=np.frombuffer(b[off:off+w*h*bits//8],np.uint8)
        if bits<8:r=((r[:,None]>>np.arange(0,8,bits))&((1<<bits)-1)).reshape(-1)
        if fmt==1:idx=r&31;alpha=(r>>5).astype(float)*255/7
        elif fmt==6:idx=r&7;alpha=(r>>3).astype(float)*255/31
        else:idx=r;alpha=np.where((idx==0)&bool(param&(1<<29)),0,255)
        po=tex+u32(b,tex+56)+u16(b,pd[a['p']])*8;pal=np.frombuffer(b[po:po+2*(int(idx.max())+1)],'<u2');c=pal[idx];rgb=np.stack([(c>>10&31),(c>>5&31),c&31],1)*255/31
        a['rgba']=np.c_[rgb,alpha*a['alpha']].reshape(h,w,4).astype(np.uint8)
    return mats

def raster(v,t,uv,mi,mats,yaw,pitch,size=64):
    c,s=np.cos(yaw),np.sin(yaw);x=v[:,0]*c-v[:,2]*s;z=v[:,0]*s+v[:,2]*c;c,s=np.cos(pitch),np.sin(pitch);y=-(v[:,1]*c-z*s);d=v[:,1]*s+z*c
    p=np.stack([x,y],1);p-=p.min(0);p*=(size-4)/max(p.max(0));p+=2
    im=np.zeros((size,size,4),np.uint8);depth=np.full((size,size),-np.inf)
    for tri,k in zip(t,mi):
        a,b,c=p[tri];u=b-a;w=c-a;det=u[0]*w[1]-u[1]*w[0]
        if abs(det)<1e-8:continue
        lo=np.maximum(0,np.floor(p[tri].min(0)).astype(int));hi=np.minimum(size-1,np.ceil(p[tri].max(0)).astype(int));xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1)+.5,np.arange(lo[1],hi[1]+1)+.5);dx=xx-a[0];dy=yy-a[1];j=(dx*w[1]-dy*w[0])/det;l=(u[0]*dy-u[1]*dx)/det;i=1-j-l
        zz=i*d[tri[0]]+j*d[tri[1]]+l*d[tri[2]];ds=depth[lo[1]:hi[1]+1,lo[0]:hi[0]+1];mask=(i>=-1e-5)&(j>=-1e-5)&(l>=-1e-5)&(zz>ds)
        if not mask.any():continue
        mat=mats[k];tx=mat['rgba'];q=i[...,None]*uv[tri[0]]+j[...,None]*uv[tri[1]]+l[...,None]*uv[tri[2]]+mat['shift'];q=np.floor(q).astype(int)
        for axis,n in [(0,tx.shape[1]),(1,tx.shape[0])]:
            if mat['par']&(1<<(16+axis)):
                q[...,axis]%=2*n if mat['par']&(1<<(18+axis)) else n
                if mat['par']&(1<<(18+axis)):q[...,axis]=np.minimum(q[...,axis],2*n-1-q[...,axis])
            else:q[...,axis]=q[...,axis].clip(0,n-1)
        col=tx[q[...,1],q[...,0]];mask&=col[...,3]>=128;ds[mask]=zz[mask];im[lo[1]:hi[1]+1,lo[0]:hi[0]+1][mask]=col[mask]
    x,y,w,h=cv2.boundingRect(im[:,:,3].copy());return im[y:y+h,x:x+w]

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('rom');a.add_argument('out',type=pathlib.Path);args=a.parse_args();args.out.mkdir(exist_ok=True);cache={};n=0
    for sid,name,k,v,t,bb,pose,uv,mi,bmd in extract(args.rom,{1,23,32,56,57,63},True):
        if pose.startswith('appear'):continue
        if sid not in cache:cache[sid]=materials(bmd)
        for yaw in range(8):
            for pitch in (25,35,45):
                im=raster(v,t,uv,mi,cache[sid],yaw*np.pi/4,np.deg2rad(pitch));
                if im.size:cv2.imwrite(str(args.out/f'{sid}-{pose}-{yaw}-{pitch}.png'),im);n+=1
        print(sid,pose,n,flush=True)