"""Separate the moving food's shadow from the neighbour's in log irradiance."""
import numpy as np
import cv2
from foodstateedit.utensils.contact_actions import smooth


def field(mask,r):
    assert mask.dtype==bool and mask.any()
    d=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE).astype(float)
    soft=cv2.GaussianBlur(d,(0,0),.12*r)
    y,x=np.gradient(soft)
    # Lipschitz soft normals give a directional penumbra without sampling the food RGB.
    features=np.stack([g*np.exp(-soft/(scale*r)) for scale in (.22,.73) for g in [np.ones_like(x),x,y]],-1)
    return d,features


def plate_log_shadow(photo,footprint,donors,*,rgb=False):
    """Estimate the bare support with the neighbour present, setting only the target field to zero."""
    assert photo.shape==(480,640,3) and photo.dtype==np.uint8 and donors.dtype==footprint.dtype==bool
    assert not (footprint&donors).any() and min(donors.sum(),footprint.sum())>100
    y,x=np.mgrid[:480,:640]
    r=np.sqrt(footprint.sum()/np.pi)
    x=(x-x[footprint].mean())/r
    y=(y-y[footprint].mean())/r
    d,T=field(footprint,r)
    lab=cv2.cvtColor(photo,cv2.COLOR_RGB2Lab).astype(float)
    plate=np.median(lab[donors],0)
    c=np.linalg.norm(lab[...,1:]-plate[1:],axis=2)
    chroma=np.median(c[footprint])
    # A saturated support can be dim in L* even with a high-SNR primary.
    strength=np.median(photo[donors],axis=0).max() if rgb else plate[0]
    assert chroma>8 and strength>80,(chroma,strength)
    strong=(c>np.maximum(12.,.60*chroma))|(lab[...,0]<.48*plate[0])
    other=(strong&(d>1.7)).astype(np.uint8)
    other=cv2.morphologyEx(other,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    _,ids,stats,_=cv2.connectedComponentsWithStats(other)
    foreground=(ids>0)&(stats[ids,cv2.CC_STAT_AREA]>.08*footprint.sum())
    near,N=field(foreground,r)
    # Complete subpixel edges of adjoining food. Food outside the original
    # contact is observed, only the newly exposed strip can receive extrapolation.
    rim=(~footprint)&strong&(near<=2.25)
    untrimmed=foreground|rim
    size=2*round(.16*r)+1
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
    opened=cv2.morphologyEx(untrimmed.astype(np.uint8),cv2.MORPH_OPEN,kernel)>0
    neighbour_mask=opened|(untrimmed&(d>.25*r))
    near,N=field(neighbour_mask,r)
    # Known plate samples include both dark and bright pixels at comparable distance from neighbours.
    design=np.concatenate((np.stack([np.ones_like(x),x,y],-1),N,T),-1)
    valid=((d>2.7)&(d<3.3*r)&(near>2.7)&(c<np.maximum(15.,.36*chroma)))|donors
    valid&=(lab[...,0]<1.30*plate[0])&(lab[...,0]>.48*plate[0])
    D=design[valid]
    target=np.log(photo[valid].astype(float)+1.)
    assert len(D)>500 and np.linalg.matrix_rank(D)==D.shape[1]
    prior=1/(1+.35*(x[valid]**2+y[valid]**2))
    weights=prior.copy()
    reg=np.diag(np.r_[.01,20.,20.,np.tile([3.,9.,9.,8.,16.,16.],2)])
    for _ in range(5):
        coef=np.linalg.solve(D.T@(weights[:,None]*D)+reg,D.T@(weights[:,None]*target))
        weights=prior/np.maximum(1.,np.linalg.norm(target-D@coef,axis=1)/.065)
    im=photo.astype(float)
    plate_light=design[...,:3]@coef[:3]
    neighbour=np.clip(N@coef[3:9],-.50,.025)
    estimate=np.exp(plate_light+neighbour)-1
    # Fade out only across the plate. Preserve actual surfaces and edges of neighbours.
    restore=1-smooth((d-.50*r)/(.85*r))
    restore*=smooth(near/4.5)
    restore[untrimmed&~neighbour_mask]=smooth(near[untrimmed&~neighbour_mask]/2.7)
    # Normalized convolution estimates the colour of a partially visible
    # adjoining surface. It never reads RGB inside the selected object.
    kernel=lambda x:cv2.GaussianBlur(x.astype(float),(0,0),1.75)
    alpha=kernel(neighbour_mask)
    side=footprint&(near<5.)
    assert np.all(alpha[side]>0) and not (neighbour_mask&footprint).any()
    edge_rgb=kernel(neighbour_mask[...,None]*im)[side]/alpha[side,None]
    mix=smooth(alpha[side]/.65)
    estimate[side]+=mix[:,None]*(edge_rgb-estimate[side])
    restore[footprint]=1.
    region=restore>0
    assert (region&footprint).sum()==footprint.sum() and not (region&neighbour_mask).any()
    # Keep visible high frequencies of the plate, where the food edge cannot leak in.
    fine=im-cv2.GaussianBlur(im,(0,0),1.25)
    estimate+=fine*(smooth((d-4)/3)*smooth((near-4)/3))[...,None]
    result=np.clip(im+(estimate-im)*restore[...,None],0,255)
    assert np.array_equal(im[~region],result[~region]) and np.isfinite(result).all()
    removed=(T@coef[9:])[region]
    info=dict(visible_plate_fit=len(D),shadow_coefficients=coef.tolist(),edited=int(region.sum()),
              predicted_target_log_contribution=np.percentile(removed,[5,50,95],axis=0).tolist(),
              fit_median_absolute=float(np.median(np.abs(D@coef-target))),
              region_delta_l1=float(np.mean(np.abs(result[region]-im[region]))))
    assert info['region_delta_l1']>0
    return result,region,info
