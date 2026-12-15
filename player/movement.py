"""Fixed-point horizontal free-movement kernel, independent of vision.
Source v4: func_02032e58, func_02033710, func_0203348c, func_020332ac.
Collision/forced motion/ladder paths are explicitly outside this kernel.
"""
from dataclasses import dataclass
import math
import numpy as np

TAU=0x6488;PI=0x3244;VMAX=0x189;ACCEL=0x28;TURN=0x324

def mul(a,b):return (int(a)*int(b)+2048)>>12
def div(a,b):
    # NitroSDK hardware division: 64/32 quotient then rounded Q12 result.
    a,b=int(a),int(b);assert b>0 and a>=0
    return (((a<<32)//b)+(1<<19))>>20
def diff(a,b):
    # JPN fix32SignedAngleDistance wraps only beyond a half turn.
    d = (b-a+PI)%TAU-PI
    return PI if d == -PI and b>a else d
def q(raw,scale):return int(np.float32(mul(raw,scale))/4096)
def bounds(mini,scale):
    def lower(k):
        l,r=-(1<<27),1<<27
        while l<r:
            m=(l+r)//2
            if q(m,scale)<k:l=m+1
            else:r=m
        return l
    return lower(mini),lower(mini+1)-1

@dataclass
class State:
    x:int;z:int;yaw:int;speed:int

class Motion:
    def __init__(self,assets):self.table=assets.sincos;self.atan=assets.atan;self.dpad=assets.dpad
    def touch(self,dx,dz):
        if dx==dz==0:return 0
        # v4 Vector3fix_Normalize (func_020c2f18): emulate the integer
        # divider/square-root path before indexing the atan LUT.
        x,z=int(dx)<<12,int(dz)<<12;sq=x*x+z*z;f=((1<<56)//sq)*math.isqrt(sq<<2)
        x,z=((f*v+(1<<44))>>45 for v in (x,z))
        return self.bearing(x,z)
    def bearing(self,x,z):
        """Atan LUT on already normalized Q12 components (including 3D normals)."""
        if x==z==0:return 0
        dx,dz=x,z
        a,b=abs(x),abs(z)
        if a==b:angle=3217
        elif a<b:angle=int(self.atan[min(128,div(a,b)>>5)])
        else:angle=6434-int(self.atan[min(128,div(b,a)>>5)])
        if dz<0:angle=PI-angle
        if dx<0:angle=-angle
        return angle%TAU
    def travel(self, yaw, target, speed, turn, ticks):
        """Flat constant-speed actor, before the next target is selected."""
        yaw = (yaw+max(-turn*ticks,min(turn*ticks,diff(yaw,target))))%TAU
        distance = mul(speed,4096-div(abs(diff(yaw,target)),PI))*ticks
        si,co = map(int,self.table[(yaw<<12)//TAU])
        return yaw,mul(si,distance),mul(co,distance)
    def step(self,s,target,ticks,run=True,instant_target=False):
        # Rotate first, use OLD speed for this displacement, then update speed.
        if target is None:target=s.yaw;run=False
        delta=diff(s.yaw,target);yaw=(s.yaw+max(-TURN*ticks,min(TURN*ticks,delta)))%TAU
        speed=s.speed;inc=ACCEL*ticks
        if run:
            nextspeed=speed+inc if speed<VMAX else VMAX if speed-VMAX<inc else speed-inc
        else:nextspeed=speed-inc if speed>0 else 0
        limit=mul(VMAX,4096-div(abs(diff(yaw,target)),PI));distance=min(speed,limit)*ticks if speed>0 else 0
        idx=(((target if instant_target else yaw)<<16)//TAU &65535)>>4
        si,co=map(int,self.table[idx]);return State(s.x+mul(si,distance),s.z+mul(co,distance),yaw,nextspeed)

def export_position(x,z):
    return dict(raw_x=int(x),raw_z=int(z),chunkx=int(x)//65536,chunkz=int(z)//65536,x=(int(x)%65536)/4096,z=(int(z)%65536)/4096)