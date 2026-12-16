"""Read static JPN col2 ground surfaces. Does not implement collision response."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from struct import unpack_from

from .rom_assets import lz,narc,nitro,script,u32

Q=4096
SUPPORTED={'F05':'F05A0000','F06':'F06A0000','D04M02':'D04A0200'}


def triangles(blob):
    # v4 0204bf44 (header offsets) -> 0204c030 (28-byte records)
    # -> 02031188 (0..8 vertices, 9..11 Q12 normal).
    version,shift=unpack_from('<II',blob)
    if version not in (2,3) or not 0<=shift<=10:
        raise ValueError('unsupported col2 encoding')
    n,start,end=u32(blob,20),u32(blob,36),u32(blob,40)
    if start<56 or start+28*n!=end or end>len(blob):
        raise ValueError('invalid col2 table')
    for v in range(n):
        record=unpack_from('<12h',blob,start+28*v)
        yield tuple(tuple(a<<shift for a in record[i:i+3]) for i in (0,3,6)),record[9:12]


def cross(a,b,c,d):
    return a*d-b*c


class Terrain:
    def __init__(self,source):
        self.grid=defaultdict(list)
        self.walls=defaultdict(list)
        self.faces=[]
        for points,normal in source:
            x0,x1=min(p[0] for p in points),max(p[0] for p in points)
            z0,z1=min(p[2] for p in points),max(p[2] for p in points)
            grid=self.grid if normal[1]>2048 else self.walls
            if normal[1]>2048:self.faces.append(points)
            for i in range(x0//(4*Q),x1//(4*Q)+1):
                for j in range(z0//(4*Q),z1//(4*Q)+1):
                    grid[i,j].append(points)

    @lru_cache(65536)
    def levels(self,x,z):
        out=[]
        for a,b,c in self.grid[x//(4*Q),z//(4*Q)]:
            u,v,s,t=b[0]-a[0],b[2]-a[2],c[0]-a[0],c[2]-a[2]
            dx,dz=x-a[0],z-a[2]
            det=cross(u,v,s,t)
            if not det:continue
            wb,wc=cross(dx,dz,s,t),cross(u,v,dx,dz)
            if det<0:wb,wc,det=-wb,-wc,-det
            if 0<=wb and 0<=wc and wb+wc<=det:
                height=a[1]+((b[1]-a[1])*wb+(c[1]-a[1])*wc+det//2)//det
                out.append(height+0x199)
        return tuple(sorted(set(out)))

    def ground(self,p,max_up=Q,max_down=10*Q):
        # 02018fbc limits the probe around previous altitude; use closest
        # highest surface in that slab (not global highest under a bridge).
        x,y,z=p
        return max((h for h in self.levels(x,z) if y-max_down<=h<=y+max_up),default=None)

    def near_wall(self,x,y,z,radius=850):
        # Conservative horizontal footprint against the static collision
        # faces. At stair risers/outside their height slab report uncertainty.
        size=4*Q; seen=set()
        for i in range((x-radius)//size,(x+radius)//size+1):
            for j in range((z-radius)//size,(z+radius)//size+1):
                for points in self.walls[i,j]:
                    if points in seen:continue
                    seen.add(points)
                    if max(p[1] for p in points)<y or min(p[1]for p in points)>y+2*Q:continue
                    for a,b in zip(points,points[1:]+points[:1]):
                        if max(a[1],b[1])<y or min(a[1],b[1])>y+2*Q:continue
                        dx,dz=b[0]-a[0],b[2]-a[2]
                        sq=dx*dx+dz*dz
                        t=min(1.,max(0.,((x-a[0])*dx+(z-a[2])*dz)/sq)) if sq else 0.
                        if (a[0]+t*dx-x)**2+(a[2]+t*dz-z)**2<radius**2:return True
        return False


@lru_cache(6)
def load_terrain(path,key):
    if key not in SUPPORTED:
        raise ValueError('no verified base terrain translation for map')
    b=Path(path).read_bytes()
    f=nitro(b)
    docs=dict(narc(b[slice(*f['data/map/'+key+'.amdj'])]))
    base=SUPPORTED[key]
    scene=next(blob for name,blob in docs.items() if name.endswith('.bmdj'))
    commands=list(script(lz(scene) if scene[0]==16 else scene))
    refs=[v[0] for op,v in commands if op==108 and v[1]==base+'.imd']
    if len(refs)!=1:raise ValueError('base collision resource not unique')
    entries=[v for op,v in commands if op==111 and v[1]==refs[0]]
    if len(entries)!=1:raise ValueError('ambiguous terrain placement')
    placements={v[0]:v for op,v in commands if op==111}
    item=entries[0]
    seen=set()
    while item:
        if item[0] in seen or item[2:5]!=[0.,0.,0.] or item[7:13]!=[1.,1.,1.,0.,0.,0.]:
            raise ValueError('base terrain not at identity transform')
        seen.add(item[0])
        item=placements[item[5]] if item[5]>=0 else None
    blob=docs[base+'.col2']
    return Terrain(triangles(lz(blob) if blob[0]==16 else blob))
