"""Native camera model for a pickup. No videos or decoder outputs enter here."""
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial.transform import Rotation, Slerp
from foodstateedit.utensils.natural_motion import apply,project
from foodstateedit.utensils.geometry import chopsticks_mesh,ChopsticksSpec
from foodstateedit.utensils.projected_pickup import pose
from foodstateedit.utensils.transfer_path import bowl_height
from foodstateedit.utensils.contact_actions import smooth
from .pickup_optics import response,unit,local_normals
from .pickup_illumination import shadow_fraction,plate_camera,plate_without_contact
from .contour_render import raster_depth_normal


def camera_model(s,d,tr,high,donors):
    cam=calibrated_scene(s,d,high,donors)
    path=Slerp(np.arange(33),Rotation.from_matrix(tr['poses_camera'][:,:3,:3]))
    assert tr['load_attached'].argmax()==15
    binding=np.linalg.solve(tr['poses_camera'][15],tr['material_poses_camera'][15])
    return dict(cam,tr=tr,path=path,binding=binding)


def calibrated_scene(s,d,high,donors):
    k=s['kind']
    state=s['state']
    W=s['W']
    K=np.diag([5/3,5/3,1.])@state['intrinsics']
    food=s['model']
    assert high.shape==(480,640,3)
    z,_=raster_depth_normal(food['vertices_source'],food['faces'][food['bottom_faces']],K,640,480)
    target=np.isfinite(z)
    donor=cv2.resize(donors.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST_EXACT)>0
    clean,area=plate_without_contact(high,target,donor)
    origin,axes,recv,lights=plate_camera(state,W,d['target'])
    # A small, inward extension of observed texels prevents plate colour leaking
    # onto a newly visible wall. Mesh and removal continue to use the same rays.
    inner=cv2.erode(target.astype('uint8'),np.ones((5,5),np.uint8))>0
    assert inner.sum()>100
    nearest=distance_transform_edt(~inner,return_distances=False,return_indices=True)
    material=high[tuple(nearest)]
    mean=np.mean((high[inner].astype(float)/255)**2.2,axis=0)
    env=cv2.GaussianBlur((high.astype('float32')/255)**2.2,(0,0),12.)
    # A locator for the reflected object's extent, not another moving shape.
    V=food['vertices_source']
    _,basis=np.linalg.eigh(np.cov(V.T))
    space=V@basis
    center=(space.max(0)+space.min(0))@basis.T/2
    radius=(space.max(0)-space.min(0))*.5
    assert np.min(radius)>0
    bg_depth=cv2.resize(state['after_depth'],(640,480),interpolation=cv2.INTER_NEAREST_EXACT)
    bg_depth[target]=z[target]
    original=(V-origin)@axes/W
    light0=shadow_fraction(recv,original,food['faces'],original,food['faces'][:0],lights)
    original_shadow=cv2.GaussianBlur(light0,(0,0),1.45)
    original_shadow+=smooth((.5-original_shadow)/.5)*(cv2.GaussianBlur(light0,(0,0),3.75)-original_shadow)
    return dict(K=K,W=W,kind=k,mesh=s['mesh'],food=food,bg_depth=bg_depth,high=high,clean=clean,
                region=area,target=target,center=center,basis=basis,radius=radius,photo_color=mean,
                texture=material,env=env,exposure=float(np.percentile(env.mean(2),80)/(.79**2.2)),
                origin=origin,axes=axes,recv=recv,lights=lights,
                old_visibility=original_shadow,shade_tool=tool_rgb,shade_food=food_rgb,rest=resting_photo,psf=.70,
                old_edge=target.astype('float32'),shadow_gain=.33,tool_normals=None)


def state_at(cam,t):
    tr=cam['tr'];W=cam['W'];n=cam['axes'][:,2]
    assert 0<=t<=32
    lo=int(t);hi=min(32,lo+1)
    loc=(hi-t)*tr['poses_camera'][lo,:3,3]+(t-lo)*tr['poses_camera'][hi,:3,3] if t<32 else tr['poses_camera'][32,:3,3]
    R=cam['path'](t).as_matrix()
    mesh=cam['mesh']
    if cam['kind']=='chopsticks':
        gap=np.interp(t,np.arange(33),tr['opening'])
        mesh=chopsticks_mesh(gap/W+2*ChopsticksSpec().tip_radius,scale=W)
    M=np.eye(4)
    if cam['kind']=='spoon' and 7<=t<=14:
        loc=loc+n*(.001*W-(loc-cam['origin'])@n-np.min(mesh['vertices']@(R.T@n)))
        dh=bowl_height(R,loc,cam['food']['underside_source'],n,W).max()
        M[:3,3]=dh*n*W
    P=pose(R,loc)
    if t>=14:
        M=P@cam['binding']
    if t==lo:
        assert np.allclose(P,tr['poses_camera'][lo],atol=1e-7,rtol=0)
        assert np.allclose(M,tr['material_poses_camera'][lo],atol=1e-7,rtol=0)
    return mesh,P,M


def receiver(cam,mesh,P,M):
    F=cam['food']
    U=cam['axes'];o=cam['origin'];W=cam['W']
    fv=(apply(M,F['vertices_source'])-o)@U/W
    tv=(apply(P,mesh['vertices'])-o)@U/W
    a=shadow_fraction(cam['recv'],fv,F['faces'],tv,mesh['faces'],cam['lights'])
    # Distant sections need a larger reconstruction kernel for a finite number
    # of area-light samples. This removes the multiple shadows of a long rod.
    soft=cv2.GaussianBlur(a,(0,0),1.45)
    wide=cv2.GaussianBlur(a,(0,0),3.75)
    soft+=smooth((.5-soft)/.5)*(wide-soft)
    v0=cam['old_visibility']
    cap=lambda x:cv2.resize(x,(640,480),interpolation=cv2.INTER_LINEAR).astype('float32')
    travel=np.linalg.norm(apply(M,cam['center'])-cam['center'])/W
    release=smooth(travel/.046)
    A=cap(soft);dA=cap(soft-v0)
    gain=cam['shadow_gain']
    background=cam['high']*np.exp(-gain*dA[...,None])
    # Original edge colour belongs to the object, external soft shadow to the receiver.
    amount=np.maximum(release*cam['region'],cam['old_edge'])
    background+=amount[...,None]*(cam['clean']*np.exp(-gain*A[...,None])-background)
    return np.clip(background,0,255).astype('float32')


def projected(mesh,depth,K):
    y,x=np.nonzero(mesh)
    return np.c_[x+.5,y+.5,np.ones(len(y))]@np.linalg.inv(K).T*depth[mesh,None]


def food_radiance(cam,P,M,mesh,points,normals,observed,direction,*,wall=None):
    K=cam['K'];W=cam['W']
    orig=(points-M[:3,3])@np.linalg.inv(M[:3,:3]).T
    u,v=project(orig,K).T-.5
    texture=cam['texture']
    colors=np.column_stack([map_coordinates(texture[...,j].astype('float32'),[v,u],order=1,mode='nearest')
                            for j in range(3)])
    if wall is not None:
        colors=wall(cam,M,orig,normals,observed,colors)
    shade=.56+.44*np.maximum(0,normals@direction)
    before=.56+.44*np.maximum(0,unit(normals@M[:3,:3])@direction)
    factor=np.where(observed,np.clip(shade/before,.74,1.32),.83*shade)
    # Trace the utensil, not the food itself, over each visible food point.
    tool=(apply(P,mesh['vertices'])-cam['origin'])@cam['axes']/W
    receivers=(points-cam['origin'])@cam['axes']/W
    # A thin tool may cast an anisotropic contact shadow close to the grip.
    mask=shadow_fraction(receivers[None],tool,mesh['faces'][:0],tool,mesh['faces'],cam['lights'][::3])[0]
    return (colors/255.)**2.2 * (factor*np.exp(-.61*mask))[:,None]


def food_rgb(cam,P,M,mesh,points,normals,observed):
    return food_radiance(cam,P,M,mesh,points,normals,observed,unit(np.array([-.28,-.33,-1.])))


def tool_rgb(cam,P,M,points,normals):
    k=cam['kind'];K=cam['K'];W=cam['W']
    rad=response(k,P,points,normals,K,W,cam['env'])*cam['exposure']
    food_axes=np.linalg.inv(M[:3,:3]).T@cam['basis']
    y=(points-apply(M,cam['center']))@food_axes/cam['radius']
    distance=np.linalg.norm(y,axis=1)
    near=np.exp(-np.maximum(0,distance-.87)/.32)
    if k=='chopsticks':
        # Dark wood, matte finish, with a contact line at the jaws.
        return rad*np.array([.63,.63,.66])*(1-.31*near[:,None])
    q=(points-P[:3,3])@P[:3,:3]/W
    N=local_normals(k,q,normals@P[:3,:3])@P[:3,:3].T
    view=unit(-points)
    ray=(2*N*np.sum(N*view,axis=1,keepdims=True)-view)@food_axes/cam['radius']
    t=np.maximum(-(ray*y).sum(1)/(ray*ray).sum(1),0)
    miss=np.linalg.norm(y+t[:,None]*ray,axis=1)
    frac=.62*smooth((1.30-miss)/.70)*smooth(t/(.015*W))
    rad+=frac[:,None]*(cam['photo_color']-rad)
    return rad*(1.-.34*near[:,None])

def layer(cam,mesh,P,M,ss,blur):
    """Radiance and coverage visible through the lens, including self-occlusion."""
    F=cam['food']
    K=cam['K']; W=cam['W']
    vf=apply(M,F['vertices_source'])
    vu=apply(P,mesh['vertices'])
    # A rectangular buffer around the actual projected geometry, not an
    # identity mask. Its boundaries do not reach the visible image content.
    screen=project(np.vstack((vf,vu)),K)
    x0,y0=np.maximum(0,np.floor(screen.min(0)-4).astype(int))
    x1,y1=np.minimum([640,480],np.ceil(screen.max(0)+4).astype(int))
    w,h=x1-x0,y1-y0
    assert w>0 and h>0
    Kh=np.array([[ss,0,-x0*ss],[0,ss,-y0*ss],[0,0,1.]])@K
    H,Wd=h*ss,w*ss
    z0=cv2.resize(cam['bg_depth'][y0:y1,x0:x1],(Wd,H),interpolation=cv2.INTER_NEAREST)
    is_top=F['observed_faces']
    norms=F['corner_normals_source']@np.linalg.inv(M[:3,:3])
    front,Nf=raster_depth_normal(vf,F['faces'][is_top],Kh,Wd,H,norms[is_top])
    back,Nb=raster_depth_normal(vf,F['faces'][~is_top],Kh,Wd,H,norms[~is_top])
    normals=cam['tool_normals']
    if normals is not None:
        assert normals.shape==(len(mesh['faces']),3,3) and cam['kind'] in ('fork','spoon')
        normals=normals@P[:3,:3].T
    tool,Nu=raster_depth_normal(vu,mesh['faces'],Kh,Wd,H,normals)
    observed=front<=back
    zf=np.minimum(front,back)
    f=(zf<=z0+.001*W)&(zf<=tool)
    u=(tool<=z0+.001*W)&(tool<zf)
    assert f.sum()>50 and not np.any(f&u)
    radiance=np.zeros((H,Wd,3),np.float32)
    positions=projected(f,zf,Kh)
    normals=np.where(observed[f,None],Nf[f],Nb[f])
    radiance[f]=cam['shade_food'](cam,P,M,mesh,positions,normals,observed[f])
    if u.any():
        radiance[u]=cam['shade_tool'](cam,P,M,projected(u,tool,Kh),Nu[u])
    else:
        assert np.min(project(vu,K)[:,0])>=639.5,'unexpected missing utensil'
    assert np.isfinite(radiance).all()
    rgb=cv2.resize(radiance,(w,h),interpolation=cv2.INTER_AREA)
    opacity=cv2.resize((f|u).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)
    sample=np.zeros((480,640,4),np.float32)
    sample[y0:y1,x0:x1,:3]=cv2.GaussianBlur(rgb,(0,0),blur)
    sample[y0:y1,x0:x1,3]=cv2.GaussianBlur(opacity,(0,0),blur)
    labels=np.zeros((480,640),np.uint8)
    labels[y0:y1,x0:x1]=cv2.resize(f.astype('uint8')+2*u.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    return sample,labels


def frame(cam,t,half_exposure_frames,ss=2,pose_at=state_at):
    mesh,P,M=pose_at(cam,t)
    bg=receiver(cam,mesh,P,M)
    rgba,labels=layer(cam,mesh,P,M,ss,cam['psf'])
    if half_exposure_frames>0 and t>0 and t<31.5:
        # Three-point Gauss-Legendre quadrature on the continuous SE(3) path.
        rgba*=4/9
        for dt in (-1,1):
            sample=t+dt*half_exposure_frames*np.sqrt(.6)
            rgba+=(5/18)*layer(cam,*pose_at(cam,sample),ss,cam['psf'])[0]
    alpha=rgba[...,3:]
    assert alpha.max()<=1.00001 and alpha.min()>=0
    linear=rgba[...,:3]+(1-alpha)*(bg/255)**2.2
    result=np.clip(255*np.clip(linear,0,1)**(1/2.2)+.5,0,255).astype('uint8')
    # The real photo is the reference while the food is at rest. Motion
    # of the incoming tool and small lighting changes are still visible.
    return cam['rest'](cam,mesh,P,M,labels,result),labels


def resting_photo(cam,mesh,P,M,labels,result):
    if np.linalg.norm(M-np.eye(4))<1e-9:
        tool=cv2.dilate((labels==2).astype('uint8'),np.ones((9,9),np.uint8))
        plate=cam['high'].astype('float32')
        contact=(labels==1)&(tool>0)
        keep=(cam['target']|(labels==1))&~(tool>0)
        assert not (keep&contact).any()
        result[keep]=plate[keep]
    return result
