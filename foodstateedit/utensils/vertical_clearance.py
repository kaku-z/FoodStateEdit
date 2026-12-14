"""Support distances between two closed meshes along the plate normal."""
import numpy as np
from numba import njit


def edges(faces):
    assert faces.ndim==2 and faces.shape[1]==3
    return np.unique(np.sort(np.vstack([faces[:,[j,(j+1)%3]] for j in range(3)]),axis=1),axis=0)


@njit(cache=True)
def vertex_face(V,T,F,sign):
    best=-np.inf
    x=y=0.
    for i,j,k in F:
        a,b,c=T[i],T[j],T[k]
        left=min(a[0],b[0],c[0]);right=max(a[0],b[0],c[0])
        top=min(a[1],b[1],c[1]);bottom=max(a[1],b[1],c[1])
        u,v=b[0]-a[0],b[1]-a[1]
        p,q=c[0]-a[0],c[1]-a[1]
        det=u*q-v*p
        if abs(det)<1.e-16:
            continue
        for t in V:
            if t[0]<left or t[0]>right or t[1]<top or t[1]>bottom:
                continue
            dx,dy=t[0]-a[0],t[1]-a[1]
            h=(dx*q-dy*p)/det
            w=(dy*u-dx*v)/det
            if min(h,w,1-h-w)<-1.e-9:
                continue
            diff=sign*(t[2]-(a[2]+h*(b[2]-a[2])+w*(c[2]-a[2])))
            if diff>best:
                x,y,best=t[0],t[1],diff
    return best,x,y


@njit(cache=True)
def max_raise(food,ff,fe,tool,tf,te):
    # A linear height difference on a triangle overlay attains its maximum
    # at a projected vertex of either mesh, or at an edge/edge crossing.
    best,x,y=vertex_face(food,tool,tf,-1.)
    d,cx,cy=vertex_face(tool,food,ff,1.)
    if d>best:
        best,x,y=d,cx,cy
    for i,j in te:
        a,b=tool[i],tool[j]
        left=min(a[0],b[0]);right=max(a[0],b[0])
        top=min(a[1],b[1]);bottom=max(a[1],b[1])
        u,v=b[0]-a[0],b[1]-a[1]
        for g,k in fe:
            c,d=food[g],food[k]
            if max(c[0],d[0])<left or min(c[0],d[0])>right:
                continue
            if max(c[1],d[1])<top or min(c[1],d[1])>bottom:
                continue
            p,q=d[0]-c[0],d[1]-c[1]
            det=u*q-v*p
            if abs(det)<1.e-16:
                continue
            dx,dy=c[0]-a[0],c[1]-a[1]
            t=(dx*q-dy*p)/det
            s=(dx*v-dy*u)/det
            if min(t,s,1-t,1-s)<-1.e-9:
                continue
            diff=a[2]+t*(b[2]-a[2])-c[2]-s*(d[2]-c[2])
            if diff>best:
                x,y,best=a[0]+t*u,a[1]+t*v,diff
    return best,x,y


def separation_cam(cam,tool):
    ff=cam['food']['faces']
    fe=edges(ff)
    tf=tool['faces']
    te=edges(tf)
    U,W,O=cam['axes'],cam['W'],cam['origin']
    fv,tv=cam['food']['vertices_source'],tool['vertices']
    def pair(P,M):
        food=(fv@M[:3,:3].T+(M[:3,3]-O))@U/W
        steel=(tv@P[:3,:3].T+(P[:3,3]-O))@U/W
        delta,x,y=max_raise(food,ff,fe,steel,tf,te)
        return delta,x,y
    return pair
