"""Optimizing post-contact orientation under source-ray ambiguity."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from foodstateedit.utensils.wrist_lift import solid_center,smooth,lift_basis,project


def source_rays(food,K):
    a,b=food['top_source'],food['underside_source']
    F=food['faces'][food['observed_faces']]
    assert F.max()<len(a) and a.shape==b.shape and a.shape[1]==3
    uv=project(a,K)
    assert np.max(abs(uv-project(b,K)))<1.e-5 and (b[:,2]>=a[:,2]-1.e-8).all()
    p,q,r=uv[F].transpose(1,0,2)
    u,v=q-p,r-p
    area=np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/2
    w=np.bincount(F.ravel(),np.repeat(area/3.,3),minlength=len(a))
    assert w.shape==(len(a),) and w.sum()>100
    return a,b,w/w.sum()


def curve(cam,m,record):
    P,M=[m[k][30:] for k in ('poses_camera','material_poses_camera')]
    link=np.linalg.solve(P[0],M[0])
    assert P.shape==M.shape==(35,4,4) and np.max(abs(P@link-M))<1.e-8
    C=solid_center(cam['food'])
    H=link[:3,:3]@C+link[:3,3]
    X=P[:,:3,:3]@H+P[:,:3,3]
    R0=P[0,:3,:3]
    spin=Rotation.from_matrix(P[-1,:3,:3]@R0.T).as_rotvec()
    n=cam['axes'][:,2]
    up=((X[-1]-X[0])@n)*n
    side=X[-1]-X[0]-up
    a,b,c=record['offsets']
    def at(u,theta):
        u=np.atleast_1d(u)
        assert u.ndim==1 and np.all((u>=0)&(u<=1)) and theta.shape==(3,)
        r=smooth(u)
        k=lift_basis(u)
        pos=X[0]+np.outer(r+a*k,up)+np.outer(r+b*k,side)
        R=Rotation.from_rotvec(np.outer(r+c*k,spin)).as_matrix()@R0
        R=R@Rotation.from_rotvec(np.outer(r,theta)).as_matrix()
        Q=np.tile(np.eye(4),(len(u),1,1))
        Q[:,:3,:3]=R
        Q[:,:3,3]=pos-R@H
        return Q,Q@link,pos
    p,mv,_=at(np.minimum(np.arange(35)/30.,1.),np.zeros(3))
    assert np.max(abs(p-P))<1.e-8 and np.max(abs(mv-M))<1.e-8
    return at


def forward_jacobian(x,K):
    d=x@K.T
    assert d[:,:,2].min()>0.
    y=d[:,:,:2]/d[:,:,2,None]
    return y,(K[:2]-y[...,None]*K[2])/d[...,2,None,None]


def endpoints(local,Q,K):
    x=local@Q[:,:3,:3].transpose(0,2,1)+Q[:,None,:3,3]
    return project(x,K)

def ray_system(cam,path):
    # Opposite ends of every ray share the material map. Preserve the
    # non-rigid volume-preserving strain already established by closure.
    K,W=cam['K'],cam['W']
    a,b,w=source_rays(cam['food'],K)
    u=np.arange(1,31)/30.
    P,M,C=path(u,np.zeros(3))
    L=np.linalg.solve(P[0],M[0])
    A,B=[x@L[:3,:3].T+L[:3,3] for x in (a,b)]
    H=P[0,:3,:3].T@(C[0]-P[0,:3,3])
    def linearized(y):
        x=y@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3]
        v,D=forward_jacobian(x,K)
        rot=np.cross(np.eye(3)[:,None,:],(y-H)[None]).transpose(1,2,0)
        return v,((D@P[:,None,:3,:3])@rot)*smooth(u)[:,None,None,None]
    x,dx=linearized(A)
    y,dy=linearized(B)
    z=(K[0,0]+K[1,1])*.5*np.linalg.norm(B-A,axis=1)[None]/C[:,2,None]
    scale2=np.mean((z*z)@w)
    assert scale2>0 and np.isfinite(scale2)
    d=np.sqrt(w[None,:]/(len(u)*scale2))
    J=((dx-dy)*d[...,None,None]).reshape(-1,3)
    residual=((x-y)*d[...,None]).ravel()
    # Extra effort for changing the direction of the whole handle.
    h=(np.array([-.45,0.,.03])*W-H)/W
    swing=np.eye(3)-np.outer(h,h)/(h@h)
    regular=np.mean(smooth(u)**2)*(.18*np.eye(3)+.55*swing)
    G=J.T@J+regular
    g=J.T@residual
    q=np.linalg.solve(G,-g)
    assert np.isfinite(q).all() and q@g<0 and np.linalg.eigvalsh(G)[0]>0
    def score(theta):
        v=path(u,theta)[0]
        diff=endpoints(A,v,K)-endpoints(B,v,K)
        E=np.sum(diff*diff,axis=-1)@w
        return dict(rms_px=float(np.sqrt(E.mean())),end_px=float(np.sqrt(E[-1])),
                    cost=float(E.mean()/scale2+theta@regular@theta),series_px=np.sqrt(E).tolist())
    dz=np.array([.3,.5,-.8])*1.e-5
    d1=score(dz)['cost']-score(-dz)['cost']
    assert abs(d1-4.*dz@g)<1.e-8,(d1,4.*dz@g)
    return q,G,g,score


def trials(q,G,g,limit):
    # Positive step lengths along descending directions in a trust region.
    eye=np.eye(3)
    directions=np.vstack([q,q*(1.-eye),-g*eye,-g])
    directions=directions[np.linalg.norm(directions,axis=1)>1.e-10]
    sphere=2*qmc.Sobol(3,seed=47).random_base2(8)-1
    directions=np.vstack([directions,sphere])
    v=directions/np.linalg.norm(directions,axis=1,keepdims=True)
    v=v[v@g<0]
    k=np.minimum(limit,-(v@g)/((v@G)*v).sum(1))
    trial=((k[:,None]*v)[:,None]*np.array([1.,.8,.6,.4,.25,.125,.0625,.03125])[:,None]).reshape(-1,3)
    change=np.sum((trial@G)*trial,axis=1)+2*trial@g
    assert np.all(change<0) and len(trial)>0
    return trial[np.argsort(change)]
