from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree

ALARM=.001
CLEARANCE=.00005
EPS=1e-10


def orient(faces,tets,x):
    faces=faces.copy()
    lookup={tuple(sorted(f)):i for i,f in enumerate(faces)}
    opposite=np.full(len(faces),-1)
    for a in range(4):
        for tet,tri in zip(tets,np.delete(tets,a,axis=1)):
            idx=lookup.get(tuple(sorted(tri)))
            if idx is not None:
                opposite[idx]=tet[a]
    assert (opposite>=0).all()
    a,b,c=x[faces].transpose(1,0,2)
    inward=np.einsum('ij,ij->i',np.cross(b-a,c-a),x[opposite]-a)>0
    faces[inward]=faces[inward][:,[0,2,1]]
    return faces


@dataclass
class Witness:
    sample:int
    face:int
    nodes:np.ndarray
    w:np.ndarray
    n:np.ndarray
    gap:float


def witness(x,faces,center,samples):
    pts=x[faces]
    centroid=pts.mean(1)
    size=np.linalg.norm(pts-centroid[:,None],axis=2).max(1)
    R=np.linalg.norm(samples-center,axis=1).max()
    keep=np.flatnonzero(np.linalg.norm(centroid-center,axis=1)<=R+size+ALARM)
    if not len(keep):
        return None
    a,b,c=pts[keep].transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    plane=((center-a)*normal).sum(1)
    valid=(plane>0)&(plane-R<=ALARM)
    ids=keep[valid]
    if not len(ids):
        return None
    n=normal[valid]
    bound=np.hypot(size[ids],np.maximum(ALARM,R-plane[valid]))+EPS
    neighbors=cKDTree(samples).query_ball_point(centroid[ids],bound)
    counts=np.fromiter(map(len,neighbors),int,count=len(ids))
    if not counts.sum():
        return None
    j=np.repeat(np.arange(len(ids)),counts)
    sample=np.concatenate(neighbors).astype(int)
    a,b,c=pts[ids[j]].transpose(1,0,2)
    u,v=b-a,c-a
    off=samples[sample]-a
    dot=lambda m,k:np.einsum('ij,ij->i',m,k)
    gap=dot(off,n[j])
    uu,vv,uv=dot(u,u),dot(v,v),dot(u,v)
    du,dv=dot(off,u),dot(off,v)
    det=uu*vv-uv**2
    s=(du*vv-dv*uv)/det
    t=(dv*uu-du*uv)/det
    ok=(s>=-1e-9)&(t>=-1e-9)&(s+t<=1+1e-9)&(gap<=ALARM)&(dot(samples[sample]-center,n[j])<0)
    if not ok.any():
        return None
    h=np.where(ok,gap,np.inf).argmin()
    tri=ids[j[h]]
    w=np.maximum([1-s[h]-t[h],s[h],t[h]],0.)
    return Witness(int(sample[h]),int(tri),faces[tri],w/w.sum(),n[j[h]],float(gap[h]))
