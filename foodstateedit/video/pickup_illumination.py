"""Optical controls for an already solved 3D pickup. No decoded video is read."""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from numba import njit

from foodstateedit.utensils.contact_actions import smooth
from foodstateedit.utensils.natural_motion import apply


def plate_without_contact(photo,footprint,donors):
    """Solve a screened Laplace equation for the receiver, including the old penumbra."""
    assert photo.dtype==np.uint8 and not (footprint&donors).any() and donors.sum()>50
    im=photo.astype(float)
    h,w=footprint.shape
    y,x=np.mgrid[:h,:w]
    r=np.sqrt(footprint.sum()/np.pi)
    dist=cv2.distanceTransform((~footprint).astype('uint8'),cv2.DIST_L2,5)
    lab=cv2.cvtColor(photo,cv2.COLOR_RGB2Lab).astype(float)
    med=np.median(lab[donors],axis=0)
    diff=np.linalg.norm(lab[...,1:]-med[1:],axis=2)
    # Only a narrow uncertain colour transition sits outside the solid. Farther
    # away, respect other objects and estimate shadow contamination on plate.
    chroma=diff>max(8.,np.percentile(diff[donors],97)+4.)
    other=((chroma|(lab[...,0]<.52*med[0]))&(dist>2.4))
    other=cv2.morphologyEx(other.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
    near=cv2.distanceTransform((~other).astype('uint8'),cv2.DIST_L2,5)
    ring=dist < .58*r+4.
    territory=ring & ~other
    # A robust local, affine plate-colour prior. Neighbour boundaries carry a
    # soft shadow into the inferred plate instead of transporting their RGB.
    support=(donors|((dist>=.50*r+3)&(dist<2.5*r)&(near>3))) & ~chroma
    support &= abs(lab[...,0]-med[0])<27
    assert support.sum()>60
    X=np.stack([np.ones_like(x),(x-x[footprint].mean())/r,(y-y[footprint].mean())/r],-1)
    D=X[support]
    B=im[support]
    weights=1./(1.+np.square(D[:,1:]).sum(-1))
    for _ in range(4):
        coef=np.linalg.solve(D.T@(weights[:,None]*D),D.T@(weights[:,None]*B))
        weights=weights/np.maximum(np.linalg.norm(D@coef-B,axis=1)/12.,1)
    prior=np.clip(X@coef,np.percentile(B,5,axis=0),np.percentile(B,95,axis=0))
    prior*=1.-.20*np.exp(-near[...,None]/(.16*r+1))
    # Data weights vanish next to the observed contact boundary.
    weight=5*smooth((dist-3.2-.22*r)/(.29*r+1))*(~chroma)
    m=int(territory.sum())
    ids=np.full((h,w),-1,int)
    ids[territory]=np.arange(m)
    yy,xx=np.where(territory)
    assert yy.min()>0 and xx.min()>0 and yy.max()<h-1 and xx.max()<w-1
    diagonal=4.+.10+weight[territory]
    rhs=.10*prior[territory]+weight[territory,None]*im[territory]
    mat=sparse.diags(diagonal,format='csr')
    for dy,dx in [(1,0),(-1,0),(0,1),(0,-1)]:
        j=ids[yy+dy,xx+dx]
        i=np.flatnonzero(j>=0)
        mat-=sparse.csr_matrix((np.ones(len(i)),(i,j[i])),shape=(m,m))
        b=j<0
        rhs[b]+=np.where(other[yy[b]+dy,xx[b]+dx,None],prior[yy[b],xx[b]],im[yy[b]+dy,xx[b]+dx])
    result=im.copy()
    result[territory]=spsolve(mat,rhs)
    fringe=(~footprint)&territory
    feather=smooth((dist-.32*r-3)/(.26*r+1))
    adhesion=smooth((3.5-near)/3.5)*smooth(dist/2.5)
    result[fringe]+=np.maximum(feather,adhesion)[fringe,None]*(im[fringe]-result[fringe])
    assert np.isfinite(result).all() and np.array_equal(result[~territory],im[~territory])
    return result,territory


@njit(cache=True)
def cast(vertices, faces, Lx, Ly, grid, px):
    # Orthographic z buffer in light coordinates. z is the height above plate.
    for f in faces:
        a,b,c=vertices[f]
        x0=(a[0]-a[2]*Lx)*px+grid.shape[1]/2
        x1=(b[0]-b[2]*Lx)*px+grid.shape[1]/2
        x2=(c[0]-c[2]*Lx)*px+grid.shape[1]/2
        y0=(a[1]-a[2]*Ly)*px+grid.shape[0]/2
        y1=(b[1]-b[2]*Ly)*px+grid.shape[0]/2
        y2=(c[1]-c[2]*Ly)*px+grid.shape[0]/2
        det=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
        if abs(det)>1e-10:
            for iy in range(max(0,int(min(y0,y1,y2))),min(grid.shape[0],int(max(y0,y1,y2))+1)):
                for ix in range(max(0,int(min(x0,x1,x2))),min(grid.shape[1],int(max(x0,x1,x2))+1)):
                    u=((ix+.5-x0)*(y2-y0)-(iy+.5-y0)*(x2-x0))/det
                    v=((x1-x0)*(iy+.5-y0)-(y1-y0)*(ix+.5-x0))/det
                    if u>=0 and v>=0 and u+v<=1:
                        z=a[2]+u*(b[2]-a[2])+v*(c[2]-a[2])
                        grid[iy,ix]=max(z,grid[iy,ix])


@njit(cache=True)
def shadow_fraction(points, food, ff, tool, tf, directions):
    h,w=points.shape[:2]
    alpha=np.zeros((h,w),np.float32)
    buffer=np.empty((1024,1024),np.float32)
    px=600.
    for lx,ly in directions:
        buffer.fill(-100.)
        cast(food,ff,lx,ly,buffer,px)
        cast(tool,tf,lx,ly,buffer,px)
        for y in range(h):
            for x in range(w):
                u,v,z=points[y,x]
                i=int(np.floor((u-z*lx)*px+512))
                j=int(np.floor((v-z*ly)*px+512))
                if 0<=i<1024 and 0<=j<1024 and buffer[j,i]>z+.002:
                    alpha[y,x]+=1.
    return alpha/len(directions)


def plate_camera(state,W,mask):
    K=state['intrinsics']
    n=state['T_plate'][:3,2]
    ex=np.array([1.,0.,0.])-n*n[0]
    ex/=np.linalg.norm(ex)
    ey=np.cross(ex,n)
    frame=np.column_stack([ex,ey,n])
    h,w=mask.shape
    y,x=np.mgrid[:h,:w]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(K).T
    center=state['T_plate'][:3,3]
    origin=rays[h//2,w//2]*(center@n)/(rays[h//2,w//2]@n)
    base=(rays*state['after_depth'][...,None]-origin)@frame/W
    # Monocular long-range surface curvature is uncertain. Keep local rises
    # relative to the slowly varying receiver, retaining neighbouring food.
    low=cv2.morphologyEx(base[:,:,2].astype('float32'),cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(51,51)))
    base[...,2]=np.clip(base[...,2]-low,0,.12)
    base[mask,2]=0.
    q=np.arange(40)
    a=q*2.399963229728653
    r=.48*np.sqrt((q+.5)/len(q))
    # Extended overhead light, projected down and right. This is a prior.
    directions=np.column_stack([-.28+r*np.cos(a),-.33+r*np.sin(a)])
    return origin,frame,base,directions
