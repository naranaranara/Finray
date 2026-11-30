"""Endpoint triangle-collapse and nonincident triangle intersection diagnostics."""

import numpy as np
from numba import njit


def hierarchy(rest, faces):
    centers = rest[faces].mean(1)
    children, spans, order = [], [], []

    def build(indices):
        i = len(children)
        children.append([-1,-1])
        spans.append([-1,-1])
        if len(indices)<=8:
            lo = len(order)
            order.extend(indices.tolist())
            spans[i] = [lo,len(order)]
        else:
            local = centers[indices]
            k = np.ptp(local,axis=0).argmax()
            idx = indices[np.argsort(local[:,k],kind="stable")]
            mid = len(idx)//2
            children[i] = [build(idx[:mid]),build(idx[mid:])]
        return i

    build(np.arange(len(faces)))
    return np.asarray(children),np.asarray(spans),np.asarray(order)


@njit
def bounds(q, faces, children, spans, order):
    fb = np.empty((len(faces),6))
    for i in range(len(faces)):
        for k in range(3):
            a,b,c = q[faces[i,0],k],q[faces[i,1],k],q[faces[i,2],k]
            fb[i,k],fb[i,k+3] = min(a,b,c),max(a,b,c)
    bb = np.empty((len(children),6))
    for i in range(len(children)-1,-1,-1):
        l,r = children[i]
        if l < 0:
            for k in range(3):
                bb[i,k],bb[i,k+3] = np.inf,-np.inf
                for j in range(spans[i,0],spans[i,1]):
                    row = order[j]
                    bb[i,k] = min(bb[i,k],fb[row,k])
                    bb[i,k+3] = max(bb[i,k+3],fb[row,k+3])
        else:
            for k in range(3):
                bb[i,k] = min(bb[l,k],bb[r,k])
                bb[i,k+3] = max(bb[l,k+3],bb[r,k+3])
    return bb,fb


@njit(inline="always")
def overlapping(a,b,tol):
    return (a[0]<=b[3]+tol and b[0]<=a[3]+tol and a[1]<=b[4]+tol and b[1]<=a[4]+tol
            and a[2]<=b[5]+tol and b[2]<=a[5]+tol)


@njit(inline="always")
def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


@njit
def separates(a,b,x,y,z,tol):
    magnitude = np.sqrt(x*x+y*y+z*z)
    if magnitude<=1e-24:
        return False
    lo,hi,lb,hb = np.inf,-np.inf,np.inf,-np.inf
    for i in range(3):
        s = x*a[i,0]+y*a[i,1]+z*a[i,2]
        t = x*b[i,0]+y*b[i,1]+z*b[i,2]
        lo,hi = min(lo,s),max(hi,s)
        lb,hb = min(lb,t),max(hb,t)
    return hi<lb-tol*magnitude or hb<lo-tol*magnitude


@njit
def intersect(a,b,tol):
    ea,eb = np.empty((3,3)),np.empty((3,3))
    for i in range(3):
        ea[i] = a[(i+1)%3]-a[i]
        eb[i] = b[(i+1)%3]-b[i]
    na,nb = cross(ea[0],ea[1]),cross(eb[0],eb[1])
    if separates(a,b,*na,tol) or separates(a,b,*nb,tol):
        return False
    for i in range(3):
        for j in range(3):
            if separates(a,b,*cross(ea[i],eb[j]),tol):
                return False
        # Extra in-plane axes handle coplanar pairs.
        if separates(a,b,*cross(na,ea[i]),tol) or separates(a,b,*cross(nb,eb[i]),tol):
            return False
    return True


@njit
def first_intersection(q, faces, children, spans, order, tol):
    bb,fb = bounds(q,faces,children,spans,order)
    stack = [(0,0)]
    while stack:
        i,j = stack.pop()
        if not overlapping(bb[i],bb[j],tol):
            continue
        li,ri = children[i]
        lj,rj = children[j]
        if li<0 and lj<0:
            for x in range(spans[i,0],spans[i,1]):
                for y in range(spans[j,0],spans[j,1]):
                    if i==j and y<=x:
                        continue
                    a,b = order[x],order[y]
                    if not overlapping(fb[a],fb[b],tol):
                        continue
                    shared = False
                    for u in range(3):
                        for v in range(3):
                            shared |= faces[a,u]==faces[b,v]
                    if not shared and intersect(q[faces[a]],q[faces[b]],tol):
                        return a,b
        elif i==j:
            stack.append((li,li))
            stack.append((li,ri))
            stack.append((ri,ri))
        elif li<0:
            stack.append((i,lj))
            stack.append((i,rj))
        elif lj<0:
            stack.append((li,j))
            stack.append((ri,j))
        else:
            stack.append((li,lj))
            stack.append((li,rj))
            stack.append((ri,lj))
            stack.append((ri,rj))
    return -1,-1
