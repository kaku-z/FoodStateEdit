"""A source-photo instance, one rigid lift, and a contacting spoon in one camera.

The backside and thickness are monocular hypotheses. No after photo is used.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, binary_propagation, distance_transform_edt, gaussian_filter, label
from scipy.spatial.transform import Rotation

CASES = {
    's10': ('sausage', (.55, .24), (.37, .24), .34),
    'r08': ('brussels_sprouts', (.73, .64), (.66, .28), .60),
    'pair_000': ('nuts', (.75, .53), (.39, .39), .43),
}


def save(path, x):
    Image.fromarray(np.uint8(np.clip(x, 0, 255))).save(path)


def depth_pass(root, source_root, model_root, cases):
    sys.path[:0] = [str(model_root/'moge'), str(model_root/'utils3d_moge')]
    import torch
    from moge.model.v2 import MoGeModel
    checkpoint = torch.load(model_root/'models/model.pt', map_location='cpu', weights_only=True)
    model = MoGeModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model']); del checkpoint
    model = model.eval().cuda()
    for case in cases:
        folder = root/case; folder.mkdir(parents=True, exist_ok=True)
        photo = Image.open(source_root/'inputs'/case/'before.png').convert('RGB')
        photo.save(folder/'source.png')
        tensor = torch.as_tensor(np.asarray(photo).copy(), device='cuda').float().permute(2,0,1)/255
        with torch.inference_mode():
            maps = model.infer(tensor, resolution_level=9, use_fp16=True)
        np.savez_compressed(folder/'maps.npz', **{k:v.cpu().numpy() for k,v in maps.items()})
        print(json.dumps({'case':case, 'stage':'depth_complete'}), flush=True)


def select_component(mask, preferred):
    ids, n = label(mask)
    h,w = mask.shape
    candidates = []
    for i in range(1,n+1):
        ys,xs = np.where(ids==i)
        if len(xs)<120 or len(xs)>.025*w*h: continue
        center = np.array([xs.mean()/w,ys.mean()/h])
        candidates.append((np.linalg.norm(center-preferred), i))
    return ids==min(candidates)[1]


def plate_geometry(points, valid, plate, all_food, selected):
    support = plate & valid & ~binary_dilation(all_food, iterations=12)
    near = binary_dilation(selected, iterations=110)
    if support.sum()<128:
        support=plate&valid&~binary_dilation(all_food,iterations=3)
    if support.sum()<32:
        raise ValueError('Insufficient observed dish surface for a stable support plane')
    if (support&near).sum()<128:near=plate
    sample = points[support & near][::4]
    center = np.median(sample, axis=0)
    for _ in range(5):
        _,_,vt = np.linalg.svd(sample-center, full_matrices=False)
        normal = vt[-1]; residual = (sample-center)@normal
        sample = sample[np.abs(residual)<np.quantile(np.abs(residual), .85)]
        center = np.median(sample, axis=0)
    if normal@center>0: normal = -normal
    right=np.array([1.,0.,0.]); right-=normal*(right@normal); right/=np.linalg.norm(right)
    return np.stack([right,np.cross(normal,right),normal], axis=1), center, support


def reconstruct_plate(rgb, support, selected, all_food, plate_mask):
    h,w=selected.shape; yy,xx=np.indices((h,w)); xx=(xx-w/2)/w; yy=(yy-h/2)/h
    design=np.stack([xx*0+1,xx,yy,xx*xx,xx*yy,yy*yy],-1)
    fit=support & binary_dilation(selected,iterations=110)
    if fit.sum()<64:fit=support
    a=design[fit]; b=rgb[fit].astype(float)
    coef=np.linalg.lstsq(a,b,rcond=None)[0]
    for _ in range(4):
        error=np.sqrt(np.mean((a@coef-b)**2,axis=1))
        weight=np.minimum(1,8/np.maximum(error,1))
        coef=np.linalg.lstsq(a*weight[:,None],b*weight[:,None],rcond=None)[0]
    plate=np.clip(design@coef,0,255)
    near=binary_dilation(selected,iterations=48)
    old_shadow=(plate.mean(-1)-gaussian_filter(rgb.astype(float),[2,2,0]).mean(-1))>5
    other=binary_dilation(all_food&~binary_dilation(selected,iterations=3),iterations=2)
    shadow_domain=near&plate_mask&~other&old_shadow
    removed=binary_propagation(selected,mask=shadow_domain|selected)
    operation=binary_dilation(removed,iterations=8)&~other
    # Harmonic boundary relaxation removes the fitted patch's hard colour contour.
    filled=rgb.astype(np.float32).copy();filled[operation]=plate[operation]
    for _ in range(240):
        average=cv2.filter2D(filled,-1,np.array([[0,.25,0],[.25,0,.25],[0,.25,0]],np.float32))
        filled[operation]=average[operation]
    alpha=np.clip(distance_transform_edt(operation)/6,0,1)
    return np.uint8(np.rint(rgb*(1-alpha[...,None])+filled*alpha[...,None])),operation


def eating_pose(plate_axes, destination, K, heading_degrees, pitch_degrees):
    """Choose a 3-D bowl frame with a requested projected handle direction."""
    x,y,z=destination
    jacobian=np.array([[K[0,0]/z,0,-K[0,0]*x/z**2],
                       [0,K[1,1]/z,-K[1,1]*y/z**2]])
    theta=np.deg2rad(heading_degrees)
    tangent=np.array([np.cos(theta),np.sin(theta),0.])
    up=plate_axes[:,2]
    handle=np.linalg.solve(np.vstack([jacobian,up]),tangent)
    handle/=np.linalg.norm(handle)
    across=np.cross(up,handle)
    # Raising the handle toward the camera gives the head a modest eating pitch.
    tilt=Rotation.from_rotvec(-across*np.deg2rad(pitch_degrees))
    normal=tilt.apply(up)
    handle=np.linalg.solve(np.vstack([jacobian,normal]),tangent)
    handle/=np.linalg.norm(handle)
    pose_axes=np.column_stack([handle,np.cross(normal,handle),normal])
    # Minimal rotation preserves the food's source yaw; the same tilt applies to
    # its underside and the spoon's support plane.
    axis=np.cross(up,normal);sine=np.linalg.norm(axis)
    rotation=Rotation.from_rotvec(axis*(np.arctan2(sine,up@normal)/max(sine,1e-12))).as_matrix()
    return pose_axes,rotation


def extend_handle_to_frame(spoon, info, lower, K, w, h):
    direction=np.asarray(info['bowl_axes_camera'])[:,0]
    neck=lower.mean(0)+.85*info['radius_ab'][0]*direction
    projected_neck=K@neck;projected_direction=K@direction
    exits=[]
    for dimension,boundary in [(0,1.06*w),(1,1.06*h)]:
        t=(boundary*neck[2]-projected_neck[dimension])/(projected_direction[dimension]-boundary*direction[2])
        if t>0:exits.append(t)
    distance=min(exits)
    along=np.maximum(0,(spoon.vertices-neck)@direction)
    stretch=distance/along.max()
    spoon.vertices+=along[:,None]*(stretch-1)*direction
    info['handle_extension_scale']=float(stretch)
    info['handle_exit_camera']=(neck+distance*direction).tolist()


def construct(root, source_root, case, lift_widths, tilt_degrees, heading_degrees, pose_mode='rigid', lift_plate_widths=.34,bowl_aspect=1.55,photographic=False,category_policy=None):
    from mld2_real_geometry_v2 import closed_patch, Render
    from mld2_real_spoon_v3 import utensil, metal_pass
    print(json.dumps({'case':case,'stage':'constructing'}),flush=True)
    if category_policy is None:food_name,preferred,target_uv,thickness_ratio=CASES[case]
    else:
        food_name=category_policy['category'];target_uv=(.5,.4)
        thickness_ratio=category_policy['thickness_width_ratio']
    folder=root/case; rgb=np.asarray(Image.open(folder/'source.png').convert('RGB'));h,w=rgb.shape[:2]
    context=source_root/'context'/case
    read=lambda name: np.asarray(Image.open(context/(name+'.png')).convert('L'))>127
    selected=select_component(read(food_name),np.array(preferred)) if category_policy is None else read('selected')
    maps=dict(np.load(folder/'maps.npz')); points=maps['points'];valid=maps['mask']&np.isfinite(points).all(-1)
    selected &= valid
    axes,plate,support=plate_geometry(points,valid,read('plate'),read('food'),selected)
    K=maps['intrinsics'].copy();K[0]*=w;K[1]*=h
    yy,xx=np.where(selected); pixels=np.c_[xx+.5,yy+.5,np.ones(len(xx))]
    rays=pixels@np.linalg.inv(K).T
    floor=float(plate@axes[:,2]); floor_points=rays*(floor/(rays@axes[:,2]))[:,None]
    planar=floor_points@axes; extent=float(max(np.ptp(planar[:,:2],axis=0)))
    dist=distance_transform_edt(selected)[selected]; profile=np.sqrt(np.clip(dist/dist.max(),0,1))
    measured=(points[selected]@axes[:,2])-floor
    rounded=extent*thickness_ratio*(.25+.75*profile)
    if pose_mode=='rigid':
        measured_map=np.zeros(selected.shape);measured_map[selected]=np.clip(measured,.04*extent,.8*extent)
        smooth=gaussian_filter(measured_map,2)/np.maximum(gaussian_filter(selected.astype(float),2),1e-6)
        heights=.65*smooth[selected]+.35*rounded
    else:heights=.3*np.clip(measured,.04*extent,.8*extent)+.7*rounded
    surface_fit=None
    if category_policy and category_policy.get('surface_reconstruction')=='quadratic':
        from category_food_surface import fit_visible_surface
        heights,surface_fit=fit_visible_surface(planar,measured,profile,extent,thickness_ratio)
    if category_policy and category_policy.get('surface_reconstruction')=='material':
        from material_bite_surface import reconstruct
        material=category_policy['material']
        if category_policy.get('preferred_action')=='scoop' and material=='soft_solid':material='cohesive_paste'
        heights,surface_fit=reconstruct(planar,measured,profile,extent,selected,material,thickness_ratio)
        if floor<0:heights=np.minimum(heights,.8*abs(floor))
    surface=rays*((floor+heights)/(rays@axes[:,2]))[:,None]
    modified=points.copy();modified[selected]=surface
    # Transport only observed food colours to the inferred side, never plate pixels.
    interior=binary_erosion(selected,iterations=3)
    _,nearest=distance_transform_edt(~interior,return_indices=True)
    colors=rgb[nearest[0,yy,xx],nearest[1,yy,xx]].astype(float)
    bottom_offsets=np.minimum(.4*heights,.09*extent*(1-profile**2)) if pose_mode=='rigid' else None
    bite=closed_patch(modified,selected,floor,axes,colors,rgb,colors,bottom_offsets=bottom_offsets)
    center=surface.mean(0)
    target_ray=np.array([target_uv[0]*w,target_uv[1]*h,1.])@np.linalg.inv(K).T
    target_height=center@axes[:,2]+lift_widths*extent
    destination=target_ray*(target_height/(target_ray@axes[:,2]))
    spoon_axes,rotation=eating_pose(axes,destination,K,heading_degrees,tilt_degrees)
    placement={};spoon_settings=dict(bowl_scale=.83)
    if pose_mode=='rigid':
        from rigid_bite_pose import plate_width,solve_pose,contact_diagnostics
        width=plate_width(read('plate'),K,axes,plate)
        if category_policy and category_policy.get('material'):
            # Width from actual observed dish points avoids ray-plane
            # intersections exploding near a wrongly estimated horizon.
            local_dish=points[read('plate')&valid]@axes
            width=float(np.quantile(local_dish[:,0],.99)-np.quantile(local_dish[:,0],.01))
        if category_policy is None:
            spoon_axes,rotation,destination,_,spoon_settings,placement=solve_pose(
                bite,center,axes,plate,K,w,h,width,heading_degrees,tilt_degrees,eating_pose,lift_plate_widths,bowl_aspect)
        else:
            from category_bite_policy import solve_scene_pose
            spoon_axes,rotation,destination,_,spoon_settings,placement=solve_scene_pose(
                bite,center,axes,plate,K,w,h,width,eating_pose,read('food'),selected,category_policy)
            heading_degrees=placement['search']['heading']
            tilt_degrees=placement['search'].get('pitch',tilt_degrees)
        target_uv=placement['target_uv']
    transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=destination-rotation@center
    transformed_lower=bite['low']@rotation.T+transform[:3,3]
    spoon,spoon_info=utensil({'low':transformed_lower},axes,np.zeros(3),rgb,pose_axes=spoon_axes,**spoon_settings)
    if pose_mode=='rigid':
        spoon_info['handle_extension_scale']=1.
        proxy_centroid=bite['complete'].vertices.mean(0)@rotation.T+transform[:3,3]
        spoon_info['contact_diagnostics']=contact_diagnostics(transformed_lower,spoon_info,proxy_centroid)
    else:extend_handle_to_frame(spoon,spoon_info,transformed_lower,K,w,h)
    print(json.dumps({'case':case,'stage':'rendering','selected_pixels':int(selected.sum())}),flush=True)
    rendered=None
    if photographic:
        from photographic_bite_render import render_target
        rendered=render_target(bite,transform,spoon,spoon_info,rgb,K,w,h)
        food_depth=rendered['food_depth'];metal_depth=rendered['metal_depth']
        food_visible=rendered['food_visible'];spoon_visible=rendered['spoon_visible'];observed_visible=rendered['observed_visible']
        save(folder/'contact_shadow.png',rendered['contact_shadow']*255)
        save(folder/'foreground_alpha.png',rendered['alpha']*255)
    else:
        renderer=Render(K,w,h)
        for key in ['top','side','bottom']:
            mesh=bite[key].copy();mesh.apply_transform(transform);renderer.add(mesh)
        food_rgb,food_depth=renderer.image()
        observed=bite['top'].copy();observed.apply_transform(transform);renderer.add(observed)
        _,observed_depth=renderer.image();renderer.close()
        metal,metal_depth=metal_pass(spoon,spoon_info,rgb,K,w,h)
        food_visible=(food_depth>0)&((metal_depth==0)|(food_depth<=metal_depth))
        spoon_visible=(metal_depth>0)&~food_visible
        observed_visible=food_visible&(observed_depth>0)&(np.abs(observed_depth-food_depth)<1e-5)
    background,old_region=reconstruct_plate(rgb,support,selected,read('food'),read('plate'))
    # Project area samples onto the inferred plane using a fixed broad light hypothesis.
    vertices=np.r_[transformed_lower,spoon.vertices[::3]]
    light_ray=-axes[:,2]+.35*axes[:,0]-.30*axes[:,1]
    projected=vertices+((floor-vertices@axes[:,2])/(light_ray@axes[:,2]))[:,None]*light_ray
    q=projected@K.T;uv=q[:,:2]/q[:,2:]; shadow=np.zeros((h,w),np.uint8)
    # Rasterize individual samples; a joint convex hull makes a triangular shadow.
    uv=np.rint(uv).astype(int); inside=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    shadow[uv[inside,1],uv[inside,0]]=255
    shadow=cv2.dilate(shadow,np.ones((5,5),np.uint8))
    shadow_alpha=gaussian_filter(shadow.astype(float)/255,max(4,.08*np.ptp(xx)))*.16*read('plate')
    composite=np.uint8(np.clip(background*(1-shadow_alpha[...,None]),0,255))
    if rendered is not None:
        composite=np.uint8(np.clip(composite*(1-rendered['alpha'][...,None])+rendered['premult'],0,255))
    else:
        composite[spoon_visible]=metal[spoon_visible];composite[food_visible]=food_rgb[food_visible]
    foreground=food_visible|spoon_visible
    domain=old_region|binary_dilation(foreground,iterations=16)|(shadow_alpha>.005)
    final_depth=maps['depth'].copy();oldrays=np.c_[np.indices((h,w))[1].ravel(),np.indices((h,w))[0].ravel(),np.ones(h*w)]@np.linalg.inv(K).T
    plane_depth=(floor/(oldrays@axes[:,2])).reshape(h,w)
    final_depth[old_region]=plane_depth[old_region]
    final_depth[food_visible]=food_depth[food_visible];final_depth[spoon_visible]=metal_depth[spoon_visible]
    lo,hi=np.quantile(final_depth[valid],[.01,.99]);depth_img=np.uint8(np.clip(1-(final_depth-lo)/(hi-lo),0,1)*255)
    for name,array in [('proxy',composite),('background',background),('depth',depth_img),('source_mask',selected*255),
        ('food_mask',food_visible*255),('observed_food_mask',observed_visible*255),('spoon_mask',spoon_visible*255),('domain',domain*255),('old_region',old_region*255),('shadow',shadow_alpha*255)]:
        save(folder/(name+'.png'),array)
    combined=bite['complete'].copy();combined.apply_transform(transform);combined.export(folder/'lifted_food.ply');spoon.export(folder/'spoon.ply')
    np.savez_compressed(folder/'geometry.npz',transform=transform,intrinsics=K,depth=final_depth,food_depth=food_depth,spoon_depth=metal_depth,plate_axes=axes,plate_point=plate)
    metadata=dict(case=case,food=food_name,source='source photograph only; no after image or annotation used',
        selected_pixels=int(selected.sum()),source_center_uv=[float(xx.mean()),float(yy.mean())],target_uv=list(target_uv),
        lift_in_bite_widths=lift_widths if pose_mode=='legacy' else None,tilt_degrees=tilt_degrees,handle_heading_degrees=heading_degrees,
        pose_mode=pose_mode,pose='Diagonal rigid spoon with a small relative food-seating rotation' if pose_mode=='rigid' else 'Shared food and bowl support-plane tilt',placement=placement,thickness_width_prior=thickness_ratio,
        measured_height_width_median=float(np.median(measured)/extent),bite_width_in_inferred_units=extent,
        spoon=spoon_info,visible_height_depth_weight=.65 if pose_mode=='rigid' else .3,
        observed_target_food_fraction=float(observed_visible.sum()/max(1,food_visible.sum())),
        hidden_surface='Inferred convex underside and category thickness prior plus MoGe visible depth; nearest interior food colour on side',
        plate='Local robust quadratic RGB fit to SAM-visible plate only',lighting='Inferred broad directional shadow; no measured illumination',
        photographic_render=rendered['record'] if rendered is not None else None,surface_fit=surface_fit)
    (folder/'geometry.json').write_text(json.dumps(metadata,indent=2))
    if category_policy and category_policy.get('material'):
        metadata.update(material=category_policy['material'],food_name=category_policy['food_name'],interior_hint=category_policy['source_plan'].get('interior',''),source_plan=category_policy['source_plan'])
    description=category_policy['description'] if category_policy else {'sausage':'single intact browned sausage slice retaining its original dark skin, thickness and soft photographed texture', 'brussels_sprouts':'single elongated piece of roasted Brussels sprout retaining its original irregular outline, dark olive-green leaves and browned skin', 'nuts':'single small brown almond retaining its original smooth softly photographed skin and elongated outline'}[food_name]
    operation=json.loads((context/'selection.json').read_text()) if (context/'selection.json').exists() else {}
    metadata['operation']=operation.get('action','whole_instance')
    if metadata['operation']=='edge_cut' and not metadata.get('material'):
        description='single small bite cut from the edge of the photographed cooked sausage, retaining the observed browned outer surface with a plausible cooked interior at the new cut'
    metadata['appearance_hint']=description;metadata['fusion_sigma']=.86 if food_name=='brussels_sprouts' else .9
    (folder/'geometry.json').write_text(json.dumps(metadata,indent=2))
    handle_side='right' if heading_degrees<90 else 'left'
    if metadata.get('material'):
        description=('spoonful of ' if metadata['operation']=='scoop' else 'piece of ')+category_policy['food_name']+', '+category_policy['description']
    exposure='leaving the plate visible'
    if category_policy and category_policy.get('material'):
        exposure=('leaving a shallow depression in the same material' if metadata['operation']=='scoop' else 'revealing '+category_policy['source_plan']['support_description'])
    prompt=f'A realistic food photograph taken just before the first bite. One {description} is resting inside a stainless steel teaspoon, visibly lifted well above the plate. The teaspoon is held at a natural oblique angle: its handle enters diagonally from the lower {handle_side} foreground, closer to the camera than its bowl. The food and spoon bowl tilt together with the food supported inside the bowl. The same piece has been removed from its original position, {exposure}. Preserve the exact location, angle and silhouette of the spoon and its food. Keep all other food, the plate, background, camera and exposure unchanged. Match the original natural photography, fine food texture, metallic reflections and soft cast shadows. The handle continues diagonally outside the frame toward the lower {handle_side}. No hand or person.'
    (folder/'prompt.txt').write_text(prompt)
    (folder/'negative_prompt.txt').write_text('hand, fingers, person, duplicate food, floating food without support, flat cutout, cartoon, CGI, new ingredients, distorted spoon, extra spoon')
    geo=folder/'geoedit';geo.mkdir(exist_ok=True)
    for src,dst in [('proxy','first_frame'),('proxy','motion_signal'),('depth','depth'),('old_region','mask_old')]:
        Image.open(folder/(src+'.png')).resize((768,576),Image.Resampling.LANCZOS if src=='proxy' else Image.Resampling.NEAREST).convert('RGB').save(geo/(dst+'.png'))
    Image.fromarray(np.uint8(foreground)*255).resize((768,576),Image.Resampling.NEAREST).convert('RGB').save(geo/'mask.png')
    (geo/'prompt.txt').write_text(prompt);(geo/'negative_prompt.txt').write_text((folder/'negative_prompt.txt').read_text())
    print(json.dumps(metadata),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--model-root',type=Path,default=Path('/host/space0/guo-z/tf-ufi/food3d_repair_20260928'))
    p.add_argument('--cases',nargs='+',default=list(CASES));p.add_argument('--stage',choices=['depth','geometry','all'],default='all')
    p.add_argument('--lift-widths',type=float,default=1.25);p.add_argument('--tilt-degrees',type=float,default=24)
    p.add_argument('--heading-degrees',type=float,default=35)
    p.add_argument('--pose-mode',choices=['rigid','legacy'],default='rigid')
    p.add_argument('--lift-plate-widths',type=float,default=.34)
    p.add_argument('--bowl-aspect',type=float,default=1.55)
    p.add_argument('--photographic',action='store_true',help='Supersampled premultiplied rendering with food-to-bowl light visibility.')
    p.add_argument('--category-policy',type=Path)
    args=p.parse_args()
    if args.stage in ('depth','all'):depth_pass(args.root,args.source_root,args.model_root,args.cases)
    if args.stage in ('geometry','all'):
        policy=json.loads(args.category_policy.read_text()) if args.category_policy else None
        for case in args.cases:construct(args.root,args.source_root,case,args.lift_widths,args.tilt_degrees,args.heading_degrees,args.pose_mode,args.lift_plate_widths,args.bowl_aspect,args.photographic,policy)


if __name__=='__main__':main()
