"""Real-photo adapters. Material labels and hidden surfaces remain hypotheses."""
import numpy as np
import hashlib
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter,map_coordinates

from foodstateedit.conservation.volume_bite import grid_normals, lighting_fit
from foodstateedit.video.control_renderer import rasterize, transform_vertices


def entity_record(source,delta,origin,cell,before,after,food):
    h=hashlib.sha256(np.ascontiguousarray(source).tobytes())
    h.update(np.asarray(delta,dtype='<f8').tobytes());h.update(np.asarray([*origin,cell],dtype='<f8').tobytes())
    vb=float(before[food].sum()*cell**2);va=float(after[food].sum()*cell**2);vr=float(delta.sum()*cell**2)
    return dict(entity_sha256=h.hexdigest(),source_before_volume=vb,source_remaining_volume=va,
                removed_volume=vr,source_balance_relative_gap=abs(vb-va-vr)/max(vb,1e-30),
                basis='Estimated bulk volume. Packing density and real food mass are not measured.')


def material_from_plan(info):
    name = str(info.get('food_name','')).lower().replace('_',' ')
    coarse = info.get('material')
    if any(word in name for word in ('mashed potato','risotto','porridge','cooked rice')):
        return 'cohesive_grain', 'named cohesive food in existing source plan'
    mapping = {'compact_solid':'rigid_piece','soft_solid':'soft_solid','granular':'loose_grain',
               'strands':'strands','liquid':'liquid','leafy':'leafy'}
    return mapping[coarse], 'existing coarse material label; no new material measurement'


def bind_uv_evidence(payload, source_mask,source=None):
    valid = binary_erosion(source_mask, iterations=1)
    if valid.sum()<16: valid=source_mask
    if not valid.any():raise ValueError('No photographed pixels for the removed entity')
    uv=payload['source_uv']; h,w=valid.shape
    atlas=np.asarray(payload.get('uv_atlas',np.zeros(len(uv),bool)),bool)   # quilted-atlas texels are not photo pixels
    x=np.clip(np.floor(uv[:,0]).astype(int),0,w-1); y=np.clip(np.floor(uv[:,1]).astype(int),0,h-1)
    bad=((~valid[y,x])|(uv[:,0]<0)|(uv[:,0]>=w)|(uv[:,1]<0)|(uv[:,1]>=h))&~atlas
    _, nearest=distance_transform_edt(~valid,return_indices=True)
    uv=uv.copy();uv[bad]=np.c_[nearest[1,y[bad],x[bad]]+.5,nearest[0,y[bad],x[bad]]+.5]
    payload['source_uv']=uv
    if source is not None:
        if 'texture' in payload:source=payload['texture'];h,w=source.shape[:2]
        tx=np.clip(np.floor(uv[:,0]).astype(int),0,w-1);ty=np.clip(np.floor(uv[:,1]).astype(int),0,h-1)
        # Hidden colours must also come from food evidence: an out-of-grid
        # sample used to leave black end caps on pasta and rigid pieces.
        color=source[ty,tx].astype(float)*.85
        if payload['bottom_faces'].any():
            color[np.unique(payload['faces'][payload['bottom_faces']])]*=.8
        payload['colors']=color.astype(np.float32)
    return dict(snapped_vertices=int(bad.sum()),vertices=len(uv),atlas_vertices=int(atlas.sum()),
                note='Nearest photographed removed-material texel and inferred hidden colour; correspondence is approximate, not a strand simulation')


def source_state(source,grid,cells,plan,T_plate,K,original_depth,support=None,support_mask=None):
    yy,xx,i,j=cells
    before=grid.height;after=plan['height_after'];removed=plan['delta']
    difference=after-before
    changed=np.abs(difference[i,j])>max(1e-10,grid.cell*1e-4)
    raised=difference[i,j]>grid.cell*1e-4
    Y=source[yy,xx]@np.array([.299,.587,.114])
    n0=grid_normals(before,grid.cell)[i,j];n1=grid_normals(after,grid.cell)[i,j]
    albedo=np.full(len(Y),max(1.,float(np.median(Y))))
    untouched=~changed
    coef=lighting_fit(n0[untouched],Y[untouched],albedo[untouched]) if untouched.sum()>20 else np.array([1.,0,0,0])
    shade=lambda n:np.clip(coef[0]+n@coef[1:],.15,None)
    gain=np.clip(shade(n1)/shade(n0),.6,1.4)
    image=source.copy()
    image[yy[changed],xx[changed]]=np.uint8(np.clip(source[yy[changed],xx[changed]]*gain[changed,None],0,255))
    exposed=changed&(after[i,j]<=grid.cell*.03)
    supported=exposed.copy() if support_mask is None else exposed&support_mask[yy,xx]
    if support is not None:image[yy[supported],xx[supported]]=support[yy[supported],xx[supported]]
    else:supported[:]=False
    mk=lambda p:np.zeros(source.shape[:2],bool)
    change_mask=mk(0);change_mask[yy[changed],xx[changed]]=True
    exposed_mask=mk(0);exposed_mask[yy[exposed],xx[exposed]]=True
    removed_mask=mk(0);removed_mask[yy[removed[i,j]>0],xx[removed[i,j]>0]]=True
    normal=T_plate[:3,2];point=T_plate[:3,3]
    rays=np.c_[xx+.5,yy+.5,np.ones(len(xx))]@np.linalg.inv(K).T
    after_depth=original_depth.copy()
    new_depth=(point@normal+after[i,j])/(rays@normal)
    after_depth[yy[changed],xx[changed]]=new_depth[changed]
    return image,change_mask,exposed_mask,removed_mask,after_depth,dict(
        changed_pixels=int(changed.sum()),raised_pixels=int(raised.sum()),exposed_pixels=int(exposed.sum()),
        exposure_unsupported_pixels=int((exposed&~supported).sum()),
        note='Both rising and falling collapse surfaces are relit. Screen-space approximation; no parallax or exact texture advection.')


def metal_environment(normals,points,source,K,roughness=.16):
    """Image-derived environment proxy plus unobserved soft overhead lights.

    A photo supplies only one directional cone, not a calibrated HDR panorama.
    Reflections outside it use an explicit neutral-room illumination prior.
    """
    N=normals/np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-12)
    view=-points/np.maximum(np.linalg.norm(points,axis=-1,keepdims=True),1e-12)
    nv=(N*view).sum(-1,keepdims=True);R=2*N*nv-view
    linear=(source.astype(float)/255)**2.2
    env=gaussian_filter(linear,(max(1,roughness*source.shape[0]*.12),max(1,roughness*source.shape[1]*.12),0))
    q=R@np.asarray(K).T
    px=q[...,0]/np.maximum(q[...,2],1e-6);py=q[...,1]/np.maximum(q[...,2],1e-6)
    valid=(R[...,2]>.08)&(px>=0)&(px<source.shape[1])&(py>=0)&(py<source.shape[0])
    reflected=np.stack([map_coordinates(env[...,k],[py,px],order=1,mode='nearest') for k in range(3)],-1)
    room=np.clip(.65*linear.mean((0,1))+.22,.18,.75)
    # Outside the observed cone, extend a blurred/desaturated image as a
    # directional environment hypothesis. A constant room value made every
    # reflection outside that narrow cone equally grey despite curved normals.
    eu=(np.arctan2(R[...,0],-R[...,2])/(2*np.pi)+.5)*(source.shape[1]-1)
    ev=(np.arcsin(np.clip(R[...,1],-1,1))/np.pi+.5)*(source.shape[0]-1)
    pano=np.stack([map_coordinates(env[...,k],[ev,eu],order=1,mode='nearest') for k in range(3)],-1)
    pano=.5*pano+.5*(pano@np.array([.299,.587,.114]))[...,None]
    radiance=np.where(valid[...,None],reflected,.2*room+.5*pano)
    window=np.exp(-((R[...,0]+.2)/.6)**2-((R[...,1]+.3)/.12)**2)*(R[...,2]<0)
    radiance+=1.6*window[...,None]
    # Broad window and narrow strip light produce curvature-dependent bands.
    for direction,strength,spread in [([-.55,-.5,-1],.65,.22),([.7,-.15,-.8],.9,.085)]:
        light=np.asarray(direction,float);light/=np.linalg.norm(light)
        lobe=np.exp(-np.maximum(0,1-(R*light).sum(-1))/(spread**2))
        radiance+=strength*lobe[...,None]
    fresnel=.86+.14*(1-np.abs(nv))**5
    return np.uint8(np.clip((np.clip(radiance*fresnel,0,1)**(1/2.2))*255,0,255))


def utensil_rgb(mesh,pose,kind,source,K,w,h,environment_intrinsics=None,environment_shader=None,bevel_pixels=0.):
    vertices=transform_vertices(mesh['vertices'],pose);faces=mesh['faces']
    f=vertices[faces];normals=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
    if bevel_pixels>0:
        # Several legacy shell fans have inconsistent winding. Orient the
        # shading normals before averaging; the depth mesh is not altered.
        normals*=np.where(np.sum(normals*(-f.mean(1)),axis=1,keepdims=True)<0,-1.,1.)
    vn=np.zeros_like(vertices)
    for k in range(3):np.add.at(vn,faces[:,k],normals)
    vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-12)
    light=np.array([-.35,-.45,-1.]);light/=np.linalg.norm(light)
    diffuse=np.abs(vn@light)
    col=mesh['colors'].astype(float)*(.5+.5*diffuse[:,None])
    if kind!='chopsticks' or environment_shader is not None:
        # Interpolate normals, then shade per pixel rather than interpolating
        # a few vertex highlights over the entire spoon bowl.
        if kind=='fork' and bevel_pixels>0:
            flat=normals/np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            fv=vertices[faces].reshape(-1,3);ff=np.arange(len(fv)).reshape(-1,3)
            encoded,depth=rasterize(fv,ff,np.repeat((flat+1)*127.5,3,axis=0),K,w,h)
        else:encoded,depth=rasterize(vertices,faces,(vn+1)*127.5,K,w,h)
        visible=np.isfinite(depth);rgb=np.zeros_like(encoded)
        yy,xx=np.nonzero(visible)
        rays=np.c_[xx+.5,yy+.5,np.ones(len(xx))]@np.linalg.inv(K).T
        points=rays*depth[visible,None]
        normal=encoded[visible].astype(float)/127.5-1
        if bevel_pixels>0:
            distance=distance_transform_edt(visible);gy,gx=np.gradient(gaussian_filter(distance,.6))
            edge=np.clip(1-distance[visible]/max(bevel_pixels,1),0,1)**2
            normal+=np.c_[-gx[visible],-gy[visible],np.zeros(len(xx))]*(.45*edge[:,None])
        shader=metal_environment if environment_shader is None else environment_shader
        rgb[visible]=shader(normal,points,source,K if environment_intrinsics is None else environment_intrinsics)
        return rgb,depth
    else:
        grain=.96+.04*np.sin(mesh['vertices'][:,0]*700)
        col*=grain[:,None]
    return rasterize(vertices,faces,col,K,w,h)


def render_state(source,after,scene_depth,after_depth,changed,payload,mesh_carry,attachment,
                 carry_attachment,K,attached,kind,opening,W,texture_source=None):
    from foodstateedit.conservation.rigid_state import render_payload
    from foodstateedit.utensils.geometry import chopsticks_mesh,ChopsticksSpec
    h,w=source.shape[:2];base=source.copy();sd=scene_depth.copy()
    if attached:base[changed]=after[changed];sd[changed]=after_depth[changed]
    sd[~np.isfinite(sd)|(sd<=0)]=np.inf
    delta=attachment@np.linalg.inv(carry_attachment)
    if kind=='chopsticks':
        mesh=chopsticks_mesh(opening/W+2*ChopsticksSpec().tip_radius,scale=W)
        urgb,uz=utensil_rgb(mesh,attachment,kind,source,K,w,h)
    else:urgb,uz=utensil_rgb(mesh_carry,delta,kind,source,K,w,h)
    if attached:frgb,fz,observed=render_payload(payload,source if texture_source is None else texture_source,K,w,h,delta_pose=delta)
    else:frgb=np.zeros_like(source);fz=np.full((h,w),np.inf);observed=np.zeros((h,w),bool)
    food=np.isfinite(fz)&(fz<=uz)&(fz<=sd+.001*W)
    tool=np.isfinite(uz)&~food&(uz<=sd+.001*W)
    # Inferred screen-space contact darkening, distinct from opaque occlusion.
    contact=gaussian_filter(food.astype(float),1.5)*tool*.25
    urgb=np.uint8(urgb*(1-contact[...,None]))
    base[tool]=urgb[tool];base[food]=frgb[food]
    depth=sd.copy();depth[food]=fz[food];depth[tool]=uz[tool]
    return base,depth,food,tool,observed&food
