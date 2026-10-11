"""Antialiased transport and food-to-utensil light occlusion.

The light is an explicit hypothesis shared with the metal renderer. Visibility
is ray traced against the moved food mesh, not inferred from generated RGB.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def resize(array, size, mode=Image.Resampling.BOX):
    return np.asarray(Image.fromarray(array).resize(size, mode))


def utensil_occlusion(food_mesh, depth, info, K):
    import trimesh
    h,w=depth.shape;axes=np.asarray(info['bowl_axes_camera'])
    center=np.asarray(info['bowl_center_camera']);a,b=info['radius_ab']
    yy,xx=np.indices((h,w));rays=np.stack([xx+.5,yy+.5,np.ones((h,w))],-1)@np.linalg.inv(K).T
    xyz=rays*depth[...,None];q=(xyz-center)@axes
    radial=(q[...,0]/a)**2+(q[...,1]/b)**2
    selected=(depth>0)&(radial<1.25)&(yy%2==0)&(xx%2==0)
    points=xyz[selected];local=q[selected]
    slope=np.c_[-2*info['bowl_curvature_height']*local[:,0]/a**2,
                 -2*info['bowl_curvature_height']*local[:,1]/b**2,np.ones(len(points))]
    normals=slope@axes.T;normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    origins=points+normals*(a*2e-4)
    intersector=trimesh.ray.ray_triangle.RayMeshIntersector(food_mesh)
    normal=axes[:,2];toward=-center/np.linalg.norm(center)
    light=2*(normal@toward)*normal-toward
    directions=[light+u*axes[:,0]+v*axes[:,1] for u,v in [(0,0),(.2,0),(-.2,0),(0,.2),(0,-.2)]]
    directions += [normal+.85*(np.cos(t)*axes[:,0]+np.sin(t)*axes[:,1]) for t in np.linspace(0,2*np.pi,8,endpoint=False)]
    blocked=[]
    for i,d in enumerate(directions):
        d=d/np.linalg.norm(d);value=np.zeros(len(points))
        for start in range(0,len(points),2048):
            chunk=origins[start:start+2048]
            locations,ids,_=intersector.intersects_location(chunk,np.broadcast_to(d,chunk.shape),multiple_hits=False)
            if len(ids):
                distance=np.linalg.norm(locations-chunk[ids],axis=1)
                value[start+ids]=1. if i<5 else np.clip(1-distance/(.8*b),0,1)
        blocked.append(value)
    direct=np.mean(blocked[:5],axis=0);ambient=np.mean(blocked[5:],axis=0)
    sparse=np.zeros((h,w),dtype='float32');sparse[selected]=.48*direct+.30*ambient
    field=gaussian_filter(sparse,1.15)/np.maximum(gaussian_filter(selected.astype('float32'),1.15),1e-6)
    field[(depth==0)|(radial>1.3)]=0
    return field,dict(method='Food-mesh ray visibility from spoon surface: five area-light samples and eight local ambient samples',
        sampled_spoon_pixels=int(len(points)),mean_direct_occlusion=float(direct.mean()),
        maximum_attenuation=float(field.max()),illumination='Same inferred strip direction as the metal pass; not a measured environment')


def render_target(bite, transform, spoon, spoon_info, source, K, w, h, supersample=3):
    from mld2_real_geometry_v2 import Render
    from mld2_real_spoon_v3 import metal_pass
    scale=supersample;ks=K.copy();ks[:2]*=scale
    renderer=Render(ks,w*scale,h*scale)
    for key in ['top','side','bottom']:
        mesh=bite[key].copy();mesh.apply_transform(transform);renderer.add(mesh)
    food_rgb,food_depth_hi=renderer.image()
    observed=bite['top'].copy();observed.apply_transform(transform);renderer.add(observed)
    _,observed_depth=renderer.image();renderer.close()
    metal,metal_depth_hi=metal_pass(spoon,spoon_info,source,ks,w*scale,h*scale,samples=1)
    food_mesh=bite['complete'].copy();food_mesh.apply_transform(transform)
    metal_depth=resize(metal_depth_hi,(w,h),Image.Resampling.NEAREST)
    occlusion,record=utensil_occlusion(food_mesh,metal_depth,spoon_info,K)
    occ_hi=resize(occlusion,(w*scale,h*scale),Image.Resampling.BILINEAR)
    metal=np.clip(metal.astype(float)*(1-occ_hi[...,None]),0,255)
    food_visible_hi=(food_depth_hi>0)&((metal_depth_hi==0)|(food_depth_hi<=metal_depth_hi))
    spoon_visible_hi=(metal_depth_hi>0)&~food_visible_hi
    observed_hi=food_visible_hi&(observed_depth>0)&(np.abs(observed_depth-food_depth_hi)<1e-5)
    fg_hi=food_visible_hi|spoon_visible_hi
    premult=np.where(food_visible_hi[...,None],food_rgb,np.where(spoon_visible_hi[...,None],metal,0)).astype('float32')
    premult=np.stack([resize(premult[...,i],(w,h)) for i in range(3)],-1)
    alpha=resize(fg_hi.astype('float32'),(w,h))
    # Apply the same modest sensor point-spread kernel to colour and coverage.
    premult=gaussian_filter(premult,(.45,.45,0));alpha=gaussian_filter(alpha,.45)
    mask=lambda m:resize(m.astype('float32'),(w,h))>.5
    food_depth=resize(food_depth_hi,(w,h),Image.Resampling.NEAREST)
    record.update(supersample=scale,point_spread_sigma_pixels=.45,compositing='Premultiplied colour and fractional coverage, then one camera-space downsample')
    return dict(premult=premult,alpha=alpha,food_depth=food_depth,metal_depth=metal_depth,
        food_visible=mask(food_visible_hi),spoon_visible=mask(spoon_visible_hi),observed_visible=mask(observed_hi),
        contact_shadow=occlusion,record=record)
