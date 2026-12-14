"""Separate foreground detail, mixed edge pixels and cast shadows from one photograph."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.special import ndtri
from .pickup_illumination import shadow_fraction
from ..utensils.contact_actions import smooth


def foreground(cam):
    mask=cam['target']
    high=cam['high']
    sigma=cam['psf']
    assert high.dtype==np.uint8 and mask.dtype==bool and .3<sigma<1.5
    distance=distance_transform_edt(~mask)
    # Optical support is wider than the geometric centre test. A half-covered
    # photosite must not be left behind while the old plate shadow dissipates.
    edge=cam['region']*smooth((4*sigma+1.35-distance)/(2*sigma))
    border=(distance>0)&(distance<=1.45)&cam['region']
    assert border.any() and edge[border].min()==1. and (edge[mask]==1.).all()
    r=np.sqrt(mask.sum()/np.pi)
    transition=cam['region']*smooth((.40*r+4-distance)/(.37*r))
    cam['old_edge']=np.maximum(edge,transition).astype('float32')
    y,x=np.nonzero(mask)
    box=np.s_[y.min()-9:y.max()+10,x.min()-9:x.max()+10]
    interior=distance_transform_edt(mask)
    im=(high[box].astype(float)/255.)**2.2
    m=mask[box].astype(float)
    inside=interior[box]
    core=inside>=2.2
    assert core.sum()>150 and core.shape==im.shape[:2]
    i=distance_transform_edt(~core,return_distances=False,return_indices=True)
    x=im[tuple(i)]
    # Approximate sensor PSF plus area integration and bilinear resampling.
    blur=lambda v:cv2.GaussianBlur(v,(0,0),np.sqrt(sigma**2+.22))
    mass=blur(m)
    # Compensate only the blur added when re-rendering the observed side.
    # The residual is a source texture correction, never applied to a generated video.
    gain=smooth((inside-1.45)/1.65)
    def predict(tex):
        return blur(m[...,None]*tex)/np.maximum(mass,.001)[...,None]
    e0=np.abs(im[core]-predict(x)[core]).mean()
    for _ in range(5):
        residual=(im-predict(x))*gain[...,None]
        x=np.clip(x+1.1*blur(residual),0,1)
        x=x[tuple(i)]
    e1=np.abs(im[core]-predict(x)[core]).mean()
    assert 0<e1<e0,(e0,e1)
    texture=cam['texture'].astype('float32')
    texture[box]=255*x**(1/2.2)
    delta=float(np.mean(np.abs(texture[mask]-cam['texture'][mask])))
    assert delta>0 and np.isfinite(texture).all()
    cam['texture']=texture
    return dict(edge_sites=int(border.sum()),expanded_sensor_area=float(edge.sum()-mask.sum()),
            soft_transition_area=float(cam['old_edge'].sum()-mask.sum()),
            linear_model_L1_before=float(e0),linear_model_L1_after=float(e1),material_delta_l1=delta)


def grid_emitters():
    pts=ndtri((np.arange(8)+.5)/8.)
    return np.stack(np.meshgrid(pts,pts),axis=2).reshape(-1,2)


def source_light(cam,emitters=grid_emitters,*,rgb=False):
    """Fit a smooth distribution of incoming light slopes to the observed penumbra."""
    mask=cam['target']
    K=cam['K'];W=cam['W']
    assert K.shape==(3,3) and W>0
    clean=cam['clean']
    high=cam['high']
    if rgb:
        # Project observation onto the support's measured colour (matched filter).
        colour=np.median(clean[mask],axis=0)
        assert colour.shape==(3,) and colour.max()>80,colour
        y=colour/np.sum(colour**2)*colour.max()
    else:
        y=np.array([.299,.587,.114])
    ratio=np.log((clean@y+2.)/(high@y+2.))
    r=np.sqrt(mask.sum()/np.pi)
    d=cv2.distanceTransform((~mask).astype('uint8'),cv2.DIST_L2,5)
    use=cam['region']&(d>=3.)&(d<=.62*r)&(clean@y>75)&(np.abs(ratio)<.60)
    assert np.count_nonzero(use)>300
    food=cam['food']
    v=(food['vertices_source']-cam['origin'])@cam['axes']/W
    f=food['faces']
    def sample(dirs):
        return shadow_fraction(cam['recv'],v,f,v,f[:0],dirs)
    def soft(a):
        fine=cv2.GaussianBlur(a,(0,0),1.45)
        return fine+smooth((.5-fine)/.5)*(cv2.GaussianBlur(a,(0,0),3.75)-fine)
    def field(a):
        return cv2.resize(a,(640,480),interpolation=cv2.INTER_LINEAR)[use]
    # Each grid column is a unit directional emitter, evaluated on the actual
    # source triangles and the local depth of the supporting surface.
    z=np.linspace(-1.15,1.15,11)
    table=np.stack(np.meshgrid(z,z),axis=2).reshape(-1,2)
    M=np.column_stack([field(cv2.GaussianBlur(sample(q[None]),(0,0),1.8)) for q in table]).astype(float)
    b=ratio[use]
    assert M.max()>.55 and M.shape==(len(b),len(table))
    theta0=np.array([-.28,-.33,.285,.285,.33])
    angular=np.array([.45,.45,.19,.19,.23])
    def residual(theta):
        a=np.exp(-.5*(((table-theta[:2])/theta[2:4])**2).sum(1))
        pred=M@(a/a.sum())*theta[4]
        e=pred-b
        robust=e*np.sqrt(2./(1+np.sqrt(1+(e/.045)**2)))
        return np.r_[robust,.012*np.sqrt(len(b))*(theta-theta0)/angular]
    sol=least_squares(residual,theta0,bounds=([-.89,-.89,.14,.14,.11],[.89,.89,.53,.53,.74]),
                      max_nfev=100)
    assert sol.success and np.isfinite(sol.x).all(),sol.message
    # Stratify a bivariate angular Gaussian into equal-power emitters.
    grid=emitters()
    assert grid.ndim==2 and grid.shape[1]==2 and np.isfinite(grid).all()
    L=sol.x[:2]+grid*sol.x[2:4]
    ref=soft(sample(L))
    old=cam['shadow_gain']*field(cam['old_visibility'])
    new=sol.x[4]*field(ref)
    err=lambda pred:float(np.mean(np.abs(pred-b)))
    stats=dict(receivers=len(b),incoming_mean=sol.x[:2].tolist(),spread=sol.x[2:4].tolist(),
               max_log_attenuation=float(sol.x[4]),input_log_L1=err(old),fitted_log_L1=err(new),
               plate_delta_l1=float(np.abs(new-old).mean()))
    assert stats['plate_delta_l1']>0
    cam.update(lights=L,old_visibility=ref,shadow_gain=float(sol.x[4]))
    return stats
