"""Oracle-only helper, not part of a deployment observer."""
import math
import numpy as np
from lens import project,H
from resources import Q

def reference(row):
    focus=np.array(row['focus'])
    dx,_,dz=np.array(row['viewed'])-focus
    yaw=math.atan2(dx,dz)
    valid=[];pixels=[]
    for actor in row.get('slots',[]):
        x,y,z=(np.array(actor['raw'])-focus)/Q
        if x*x+z*z>22**2:continue
        u,v=project([x,z],yaw,y+H)
        if -18<=u<=274 and -18<=v<=210:
            pixels.append((actor['species'],float(u),float(v)))
            valid.append(actor)
    return yaw,pixels,valid

def stats(values):
    if not values:return None
    return dict(zip(('n','p50','p95','max'),[len(values),*np.round(np.percentile(values,[50,95,100]),5).tolist()]))
