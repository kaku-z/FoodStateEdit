"""Robust transport of measured surface shading, solved once on the source photograph."""
import numpy as np
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from scipy.ndimage import distance_transform_edt
from scipy.optimize import brentq


def material_band(cam):
    # Only connect adjacent pixels of the same observed surface. No donors from the outline.
    texture=cam['texture']
    mask=cam['target']
    sigma=float(cam['psf'])
    assert mask.dtype==bool and texture.shape==(480,640,3) and texture.dtype==np.float32
    assert .30<sigma<1.50 and mask.sum()>150
    d=distance_transform_edt(mask)
    inside=d>=2.2
    Y,X=np.nonzero(inside)
    n=Y.size
    assert n>150 and X.min()>0 and Y.min()>0 and X.max()<639 and Y.max()<479
    ix=np.full(mask.shape,-1,np.int32)
    ix[Y,X]=np.arange(n)
    i,j=ix[Y,X],np.stack([ix[Y+1,X],ix[Y,X+1]])
    ok=j>=0
    a,b=np.broadcast_to(i,j.shape)[ok],j[ok]
    L=coo_matrix((np.repeat([1.,-1.],2*len(a)),(np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=(n,n)).tocsr()
    assert np.max(abs(L@np.ones(n)))==0.
    # Spectral uncertainty. The derivative energy picks the characteristic scale of this food.
    y=(cam['high'][inside].astype(float)/255.)**2.2 @ [.2126,.7152,.0722]
    phot=np.log(y+(.5/255.)**2.2)
    I=eye(n,format='csr')
    detail=spsolve(I+(.5*sigma*sigma)*L,phot)
    v=detail-detail.mean()
    tau=float((v@v)/(v@(L@v)))
    assert np.isfinite(tau) and tau>0.
    # For unknown blur (I+sL)^-1, 0<=s<=tau, K=2I-(I+tau L/2)^-1.
    delta=detail-spsolve(I+(.5*tau)*L,detail)
    assert abs(delta.mean())<1.e-9 and np.mean(abs(delta))>0
    fade=np.clip((d[inside]-2.2)/(2*sigma),0.,1.)
    fade*=fade*(3.-2.*fade)
    rgb=texture[inside].astype(float)/255.
    assert 0.<=rgb.min()<rgb.max()<=1.+1.e-6 and np.mean(fade)>0
    mass=rgb**2.2 @ [.2126,.7152,.0722]
    ceiling=-2.2*np.log(np.maximum(rgb.max(1),np.finfo(float).tiny))
    # Normalise after imposing channel headroom, to conserve diffuse luminance.
    def gain(c):
        return np.minimum(fade*(delta-c),np.maximum(0.,ceiling))
    c=brentq(lambda value: mass @ np.expm1(gain(value)),delta.min(),delta.max(),xtol=1.e-14)
    g=gain(c)
    before=texture[inside].copy()
    full=texture.copy()
    full[inside]=255*rgb*np.exp(g/2.2)[:,None]
    after=full[inside]
    err=abs(float(mass@np.expm1(g)))/mass.sum()
    energy=abs(((after.astype(float)/255.)**2.2 @ np.array([.2126,.7152,.0722])).sum()/mass.sum()-1.)
    assert err<1.e-11 and energy<1.e-6
    assert np.array_equal(full[~inside],texture[~inside]) and after.min()>=0 and after.max()<=255.0001
    change=abs(after-before).mean()
    assert change>0. and np.isfinite(full).all()
    report=dict(pixels=int(n),links=len(a),psf=sigma,tau=tau,blur_endpoint_px=float(np.sqrt(2*tau)),
                material_l1=float(change),relative_linear_luma_delta=float(energy),solver_error=float(err),
                log_gain_p01_p50_p99=np.percentile(g,[1,50,99]).tolist(),headroom_limited=int((g>=ceiling).sum()))
    print('material_band',report,flush=True)
    return full,report


def in_motion(original,peak,mask,progress):
    """Interpolate in radiance. A fixed curve carries one unchanged tone field with the load."""
    assert 0.<progress<=1.
    extent=progress*progress*(3.-2.*progress)
    out=original.copy()
    out[mask]=255*((1.-extent)*(original[mask]/255.)**2.2+extent*(peak[mask]/255.)**2.2)**(1./2.2)
    return out
