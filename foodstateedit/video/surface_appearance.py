"""Shared surface/light conditions, separate from any video model or sampler.

Photographed texture is transported and mildly relit. Hidden texture, lighting,
reflections and exposed support remain explicit hypotheses, not observations.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, binary_dilation
from PIL import Image
from foodstateedit.utensils.natural_motion import apply, unit
from foodstateedit.utensils.contact_actions import smooth, axis_rotation
from .control_bundle import write_json

LIGHT=unit(np.array([-.35,-.45,-1.]))


def blend_source_seam(source, previous, coverage, state, W):
    """Fit visible plate illumination; fuse a small band without changing food."""
    from foodstateedit.paired_exposure.band_fusion import band_fusion
    K=state['intrinsics'];h,w=coverage.shape;yy,xx=np.mgrid[:h,:w]
    rays=np.stack([xx+.5,yy+.5,np.ones_like(xx)],-1)@np.linalg.inv(K).T
    T=state['T_plate'];height=(rays*state['original_depth'][...,None]-T[:3,3])@T[:3,2]
    removed=coverage>.02;radius=max(2,round(max(h,w)/160))
    distance=distance_transform_edt(~removed)
    plate=np.isfinite(height)&(np.abs(height)<.018*W)&~binary_dilation(removed,iterations=2)
    donors=plate&(distance<max(35,10*radius))
    y,x=np.nonzero(removed)
    u=(xx-x.mean())/max(30.,np.ptp(x))
    v=(yy-y.mean())/max(30.,np.ptp(y))
    basis=np.stack([np.ones_like(u),u,v,u*u,u*v,v*v],-1)
    X=basis[donors];Y=source[donors].astype(float)
    if len(X)<32:
        return previous.copy(),removed,dict(plate_samples=len(X),updated=False,reason='insufficient visible support evidence')
    weight=np.ones(len(X));coef=None
    for _ in range(4):
        coef=np.linalg.solve(X.T@(X*weight[:,None])+np.eye(6)*.2, X.T@(Y*weight[:,None]))
        residual=np.linalg.norm(X@coef-Y,axis=1);weight=np.minimum(1,12/np.maximum(residual,1))
    fit=np.clip(basis@coef,0,255)
    operation=removed|((distance<=radius*2)&plate)
    # The fitted plane is not semantic proof that the hole contains plate.
    # Never extrapolate it through an unobserved hole: that produced black
    # patches on mixed food. Keep the prior interior and only correct the
    # visible outer plate band by a bounded amount.
    proposal=previous.astype(float).copy();outer=operation&~removed
    proposal[outer]=source[outer]+np.clip(fit[outer]-source[outer],-12,12)
    proposal=np.uint8(np.clip(proposal,0,255))
    # Preserve genuine retained-food boundaries. Only visible plate expands.
    fused=band_fusion(source,proposal,operation,removed,width=radius)
    core=removed&(distance_transform_edt(operation)>radius)
    assert np.array_equal(fused[core],previous[core])
    report=dict(updated=True,plate_samples=int(donors.sum()),operation_pixels=int(operation.sum()),
                outer_band_source_px=radius*2,interior_proposal_preserved=True,
                unchanged_deep_core_pixels=int(core.sum()),
                method='bounded visible-plate correction + band Poisson; no interior extrapolation',
                limitations='Support and illumination inferred from fitted depth; not paired truth')
    return fused,operation,report


def reveal_carry_surface(meta,entity,tool,bind,state,tr,W):
    """Small wrist roll after clearance, preserving the exact rigid grasp."""
    from .scene_space import canonical_mesh, projected_canvas
    out={k:v.copy() for k,v in tr.items()};K=projected_canvas(meta,state['intrinsics'])
    final=tr['material_poses_camera'][-1];centre=apply(final,entity['vertices_source']).mean(0)
    axis=tr['poses_camera'][-1,:3,0];v=entity['vertices_source'];faces=entity['faces']
    side=~(entity['observed_faces']|entity['bottom_faces']);options=[]
    mesh=canonical_mesh(meta['utensil'],tool,bind,tr,W,-1)
    head=mesh['vertices'][mesh['vertices'][:,0]>-.15*W]
    for angle in [0,-8,8]:
        R=axis_rotation(axis,np.deg2rad(angle));D=np.eye(4);D[:3,:3]=R;D[:3,3]=centre-R@centre
        if meta['utensil']=='spoon' and (D@tr['poses_camera'][-1])[:3,2]@state['T_plate'][:3,2]<.8:continue
        pv=apply(D@final,v);tv=apply(D@tr['poses_camera'][-1],head)
        q=np.vstack([pv,tv])@K.T;uv=q[:,:2]/q[:,2:]
        if (uv.min(0)<3).any() or (uv.max(0)>np.array(meta['size'])-3).any():continue
        f=pv[faces];n=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]);view=-f.mean(1)
        weight=np.maximum(0,np.sum(n*view,1))/np.maximum(np.linalg.norm(view,axis=1)**3,1e-9)
        score=weight[side].sum()/max(weight.sum(),1e-12)
        options.append((score,angle))
    angle=max(options,key=lambda x:x[0])[1] if options else 0
    for frame in range(66,len(tr['poses_camera'])):
        theta=angle*smooth((frame-66)/24);R=axis_rotation(tr['poses_camera'][frame,:3,0],np.deg2rad(theta))
        c=apply(tr['material_poses_camera'][frame],v).mean(0);D=np.eye(4);D[:3,:3]=R;D[:3,3]=c-R@c
        for name in ['poses_camera','material_poses_camera']:out[name][frame]=D@tr[name][frame]
    attached=tr['load_attached'];relative=np.linalg.inv(out['poses_camera'][attached])@out['material_poses_camera'][attached]
    assert np.max(np.abs(relative-relative[0]))<1e-10
    return out,dict(roll_degrees=angle,frames=[66,90],purpose='show a side after clearance without reshaping or sliding the load')


def tool_reflection(normals,points,source,K,plate,kind,pose,W):
    from scipy.ndimage import map_coordinates
    N=normals/np.maximum(np.linalg.norm(normals,axis=-1,keepdims=True),1e-9)
    V=-points/np.maximum(np.linalg.norm(points,axis=-1,keepdims=True),1e-9)
    nv=np.sum(N*V,axis=-1);N=np.where((nv<0)[:,None],-N,N);nv=np.abs(nv)
    R=2*N*nv[:,None]-V
    if kind=='chopsticks':
        local=(points-pose[:3,3])@pose[:3,:3];angle=np.arctan2(local[:,2],local[:,1])
        grain=.94+.06*np.sin(15*angle+.25*np.sin(20*local[:,0]/W))
        diffuse=.52+.48*np.maximum(0,N@LIGHT)
        H=V+LIGHT;H/=np.maximum(np.linalg.norm(H,axis=1,keepdims=True),1e-9)
        spec=.1*np.maximum(0,np.sum(N*H,axis=1))**36
        rgb=np.array([.38,.17,.055])*diffuse[:,None]*grain[:,None]+spec[:,None]
        return np.uint8(np.clip(rgb,0,1)**(1/2.2)*255)
    linear=(source.astype(float)/255)**2.2
    env=gaussian_filter(linear,(2.,2.,0));n=plate[:3,2];origin=plate[:3,3]
    denominator=R@n;t=((origin-points)@n)/np.where(np.abs(denominator)>1e-8,denominator,1.)
    hit=points+np.maximum(0,t)[:,None]*R;q=hit@K.T
    x=q[:,0]/np.maximum(q[:,2],1e-8)-.5;y=q[:,1]/np.maximum(q[:,2],1e-8)-.5
    valid=(t>0)&(denominator<-.03)&(x>=0)&(x<source.shape[1])&(y>=0)&(y<source.shape[0])
    local=np.stack([map_coordinates(env[...,k],[y,x],order=1,mode='nearest') for k in range(3)],-1)
    room=np.clip(.25+.45*linear.mean((0,1)),.2,.7)
    sky=np.maximum(0,R@n)
    eu=(np.arctan2(R[:,0],-R[:,2])/(2*np.pi)+.5)*(source.shape[1]-1)
    ev=(np.arcsin(np.clip(R[:,1],-1,1))/np.pi+.5)*(source.shape[0]-1)
    tint=np.stack([map_coordinates(env[...,k],[ev,eu],order=1,mode='nearest') for k in range(3)],-1)
    radiance=(.78*room+.22*tint)*(.55+.65*sky[:,None])
    radiance[valid]=.12+local[valid]*1.1
    for direction,strength,spread in [([-.6,-.7,-1],2.4,.25),([.8,-.1,-.7],1.6,.1)]:
        light=unit(direction);lobe=np.exp(-np.maximum(0,1-R@light)/(spread**2))
        radiance+=strength*lobe[:,None]
    # A fixed soft room window is expressed in the plate's world frame. A
    # constant unobserved hemisphere otherwise makes curved metal look flat.
    sx=R@plate[:3,0];sy=R@plate[:3,1]
    sigmoid=lambda a:1/(1+np.exp(np.clip(-a,-60,60)))
    window=sigmoid((.62-np.abs(sx+.12))/.055)*sigmoid((.23-np.abs(sy-.12))/.045)*(sky>0)
    radiance+=1.8*window[:,None]
    camera_direction=-unit(plate[:3,3])
    camera=np.exp(-np.maximum(0,1-R@camera_direction)/.045)
    radiance*=1-.65*camera[:,None]
    radiance*=.88+.12*(1-nv[:,None])**5
    # Compress rather than clip large highlights into uniform white patches.
    color=radiance/(.65+radiance)
    return np.uint8(np.clip(color,0,1)**(1/2.2)*255)


def food_surface(entity,source,pose,K,w,h,photo_mask):
    from .control_renderer import rasterize
    from .contour_render import raster_depth_normal
    v=apply(pose,entity['vertices_source']);faces=entity['faces'];observed=entity['observed_faces']
    uv=entity['source_uv'].copy();count=len(entity['top_source'])
    # A continuous boundary-to-interior map gives the wall actual source
    # variation. It remains inferred exterior-material continuation, not a scan.
    centre=np.median(uv[:count],axis=0);uv[count:]=.65*uv[count:]+.35*centre
    nearest=distance_transform_edt(~photo_mask,return_distances=False,return_indices=True)
    ux=np.clip(np.floor(uv[count:,0]).astype(int),0,source.shape[1]-1)
    uy=np.clip(np.floor(uv[count:,1]).astype(int),0,source.shape[0]-1)
    uv[count:]=np.c_[nearest[1,uy,ux]+.5,nearest[0,uy,ux]+.5]
    rgb,z=rasterize(v,faces[~observed],entity['colors'],K,w,h,uv=uv,texture=entity.get('texture',source))
    top,tz=rasterize(v,faces[observed],entity['colors'],K,w,h,uv=entity['source_uv'],texture=entity.get('texture',source))
    photo=np.isfinite(tz)&(tz<=z);rgb[photo]=top[photo];z=np.minimum(z,tz)
    normals=entity['corner_normals_source']@pose[:3,:3].T
    _,N=raster_depth_normal(v,faces,K,w,h,normals)
    valid=np.isfinite(z);Ns=N[valid]@pose[:3,:3]
    shade=lambda a:.58+.42*np.maximum(0,a@LIGHT)
    gain=np.clip(shade(N[valid])/np.maximum(shade(Ns),.1),.7,1.4)
    hidden=~photo[valid];gain[hidden]*=np.clip(shade(N[valid][hidden])/.82,.65,1.1)
    linear=(rgb[valid].astype(float)/255)**2.2
    rgb[valid]=np.uint8(np.clip(linear*gain[:,None],0,1)**(1/2.2)*255)
    return rgb,z,photo


def render_surface_state(meta,entity,tool,bind,state,tr,geometry,source,after,destination,frame=-1,edit_mask=None,supersampling=2,tool_contrast=None,return_fields=False):
    from .contour_render import _scene, area_down, raster_depth_normal
    from .scene_space import canonical_mesh,canvas_field,projected_canvas
    from foodstateedit.utensils.real_scene import utensil_rgb
    w,h=meta['size'];ss=supersampling;W=geometry.get('action_scale',geometry['plate_width'])
    _,Kh,scene=_scene(meta,state,entity,ss)
    mesh=canonical_mesh(meta['utensil'],tool,bind,tr,W,frame);pose=tr['poses_camera'][frame]
    shader=lambda N,P,S,K:tool_reflection(N,P,S,K,state['T_plate'],meta['utensil'],pose,W)
    if tool_contrast is None:
        urgb,uz=utensil_rgb(mesh,pose,meta['utensil'],source,Kh,w*ss,h*ss,
                           environment_intrinsics=state['intrinsics'],environment_shader=shader,bevel_pixels=1.4*ss)
    else:
        uz,_=raster_depth_normal(apply(pose,mesh['vertices']),mesh['faces'],Kh,w*ss,h*ss)
    food_pose=tr['material_poses_camera'][frame]
    frgb,fz,photo=food_surface(entity,source,food_pose,Kh,w*ss,h*ss,state['continuous_coverage']>.5)
    fm=np.isfinite(fz)&(fz<=uz)&(fz<=scene+.001*W)
    tm=np.isfinite(uz)&~fm&(uz<=scene+.001*W)
    food=area_down(fm.astype(np.float32),w,h);tool_mask=area_down(tm.astype(np.float32),w,h)
    observed=area_down((fm&photo).astype(np.float32),w,h);hidden=np.maximum(0,food-observed)
    background=canvas_field(after,meta).astype(float)
    # A soft receiver shadow supplies separation/contact cues. It is an
    # inferred condition and is free for the video generator to revise.
    n=state['T_plate'][:3,2];p=state['T_plate'][:3,3];vertices=apply(food_pose,entity['vertices_source'])
    height=(vertices-p)@n;projected=vertices-(height/max(n@LIGHT,.2))[:,None]*LIGHT
    K=projected_canvas(meta,state['intrinsics'])
    shadow_z,_=raster_depth_normal(projected,entity['faces'][entity['observed_faces']],K,w,h)
    shadow=np.isfinite(shadow_z).astype(float)
    moved=np.linalg.norm(apply(food_pose,entity['vertices_source']).mean(0)-entity['vertices_source'].mean(0))/W
    fade=smooth(moved/.025)
    shadow=gaussian_filter(shadow,2+6*max(0,float(height.mean()/W)))*.2*fade
    # Only darken projected plate receivers, never arbitrary retained food.
    scene_low=area_down(scene,w,h);yy,xx=np.mgrid[:h,:w]
    rays=np.stack([xx+.5,yy+.5,np.ones_like(xx)],-1)@np.linalg.inv(K).T
    plate_depth=(p@n)/(rays@n)
    shadow*=np.abs(scene_low-plate_depth)<.025*W
    background*=1-shadow[...,None]
    contact=gaussian_filter(food,1.7)*tool_mask*.18
    color=np.zeros((h*ss,w*ss,3),float);color[fm]=frgb[fm]
    if tool_contrast is None:
        color[tm]=urgb[tm]
    rgb=area_down(color,w,h);rgb*=1-contact[...,None]
    coverage=np.clip(food+tool_mask,0,1)
    if tool_contrast is None:
        RGB=rgb+background*(1-coverage[...,None])
    else:
        # Occupancy changes the receiver luminance without supplying a
        # rendered utensil color, specular lobe or texture.
        occupancy=gaussian_filter(tool_mask,1.5)
        RGB=(rgb+background*(1-food[...,None]))*(1-tool_contrast*occupancy[...,None]*(1-food[...,None]))
    image=np.uint8(np.clip(RGB,0,255))
    if return_fields:
        shadow_vertices=apply(pose,mesh['vertices'])
        dist=(shadow_vertices-p)@n
        shadow_vertices-=dist[:,None]*LIGHT/max(n@LIGHT,.2)
        tz,_=raster_depth_normal(shadow_vertices,mesh['faces'],K,w,h)
        receiver=(np.abs(scene_low-plate_depth)<.025*W)&(coverage<.01)
        shadow_zone=(gaussian_filter(np.isfinite(tz).astype(float),3)>.025)|(shadow>.005)
        return image,dict(tool=tool_mask,food=food,shadow=shadow_zone&receiver&(exposed_receiver(edit_mask,meta,w,h)==0))
    exposed=canvas_field(edit_mask.astype(np.uint8)*255,meta).astype(float)/255 if edit_mask is not None else np.zeros((h,w))
    inferred=np.maximum(hidden,np.maximum(exposed*(1-coverage),shadow>0.005))
    region=np.clip(coverage+inferred,0,1)
    confidence=np.ones((h,w));confidence[inferred>.01]=.4;confidence[tool_mask>.01]=.35
    confidence[hidden>.01]=.45;confidence[observed>.01]=.9
    if destination is None:return image
    d=destination;d.mkdir(parents=True,exist_ok=True)
    Image.fromarray(image).save(d/'last_reference.png')
    maps=dict(food=food,tool=tool_mask,observed=observed,inferred=inferred)
    for name,mask in maps.items():Image.fromarray(np.uint8(np.clip(mask*255,0,255))).save(d/(name+'_mask.png'))
    for name,mask in [('appearance_confidence',confidence),('appearance_region',region)]:
        Image.fromarray(np.uint8(np.clip(mask*255,0,255))).save(d/(name+'.png'))
    return image


def exposed_receiver(edit_mask,meta,w,h):
    from .scene_space import canvas_field
    if edit_mask is None:
        return np.zeros((h,w))
    return canvas_field(edit_mask.astype(np.uint8)*255,meta,nearest=True)
