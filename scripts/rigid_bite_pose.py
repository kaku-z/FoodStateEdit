"""A fixed utensil shape and an off-frame grasp jointly determine its pose."""
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def plate_width(mask, K, axes, point):
    yy,xx=np.where(mask)
    rays=np.c_[xx,yy,np.ones(len(xx))]@np.linalg.inv(K).T
    normal=axes[:,2];xyz=rays*((point@normal)/(rays@normal))[:,None]
    local=xyz@axes
    return float(np.quantile(local[:,0],.99)-np.quantile(local[:,0],.01))


def solve_pose(bite,center,plate_axes,plate_point,K,w,h,width,heading,pitch,frame_function,lift_plate_widths=.34,bowl_aspect=1.55,grip_uv=(1.035,.86),bowl_radius_plate=.12,seating_cache=None):
    a=bowl_radius_plate*width;aspect=bowl_aspect;b=a/aspect;curvature=.18*b;ratio=3.4
    lower=bite['low'];local=lower@plate_axes
    _,vectors=np.linalg.eigh(np.cov(local[:,:2].T));major=plate_axes[:,:2]@vectors[:,-1]
    if major@plate_axes[:,0]<0:major=-major
    source_frame=np.column_stack([major,np.cross(plate_axes[:,2],major),plate_axes[:,2]])
    lower_local=(lower-center)@source_frame
    centroid_local=(bite['complete'].vertices.mean(0)-center)@source_frame
    def seating_energy(angles):
        seat=Rotation.from_euler('xy',angles,degrees=True).as_matrix()
        q=lower_local@seat.T;xy=q[:,:2].mean(0)
        radial=((q[:,0]-xy[0])/a)**2+((q[:,1]-xy[1])/b)**2
        inside=radial<1
        elevation=np.max(curvature*radial[inside]-q[inside,2])
        return elevation+(seat@centroid_local)[2]+20*a*max(0,.90-inside.mean())**2
    if seating_cache is not None and 'angles' in seating_cache:angles=seating_cache['angles']
    else:
        settled=minimize(seating_energy,[0.,0.],method='Powell',bounds=[(-18,18),(-18,18)],
                         options=dict(xtol=.02,ftol=1e-7,maxiter=45))
        angles=settled.x
        if seating_cache is not None:seating_cache['angles']=angles
    seat=Rotation.from_euler('xy',angles,degrees=True).as_matrix()
    floor=float(plate_point@plate_axes[:,2]);food_height=float((center-lower.mean(0))@plate_axes[:,2])
    requested_lift=lift_plate_widths*width
    # A near edge-on support plane can make a plate-relative lift cross the
    # camera centre. Both sign and camera-space depth must remain physical.
    lift=min(requested_lift,max(.01*width,.65*abs(floor)-max(0,food_height)))
    height=float(floor+lift+food_height)
    if floor<0:height=min(height,.15*floor)
    grip=np.array(grip_uv)*[w,h]
    def evaluate(uv):
        ray=np.array([uv[0]*w,uv[1]*h,1.])@np.linalg.inv(K).T
        destination=ray*(height/(ray@plate_axes[:,2]))
        axes,_=frame_function(plate_axes,destination,K,heading,pitch)
        rotation=axes@seat@source_frame.T
        moved=(lower-center)@rotation.T+destination
        q=moved@axes;xy=q[:,:2].mean(0)
        radial=((q[:,0]-xy[0])/a)**2+((q[:,1]-xy[1])/b)**2
        inside=radial<1.;floor=np.min(q[inside,2]-curvature*radial[inside])
        tip=np.array([xy[0]+(2*ratio-1)*a,xy[1],floor+curvature+.06*b])@axes.T
        projected=K@tip;tip_uv=projected[:2]/projected[2]
        return tip_uv,axes,rotation,destination,moved,tip
    solution=least_squares(lambda uv:(evaluate(uv)[0]-grip)/np.array([w,h]),
                           [.66,.40],bounds=([.20,.10],[.90,.85]),max_nfev=60)
    tip,axes,rotation,destination,moved,tip_camera=evaluate(solution.x)
    settings=dict(bowl_radius=a,length_ratio=ratio,bowl_aspect=aspect,curvature_ratio=.18)
    record=dict(mode='rigid utensil; solved full-object placement without handle deformation',
        plate_width=width,bowl_length_over_plate_width=2*bowl_radius_plate,total_length_over_bowl_length=ratio,
        grasp_depth_over_head=float(tip_camera[2]/destination[2]),
        head_camera_depth=float(destination[2]),grasp_camera_depth=float(tip_camera[2]),
        grasp_target_uv=(grip/[w,h]).tolist(),grasp_projected_uv=(tip/[w,h]).tolist(),
        grasp_reprojection_error_pixels=float(np.linalg.norm(tip-grip)),target_uv=solution.x.tolist(),
        lift_over_plate_width=float((height-floor-food_height)/width),requested_lift_over_plate_width=lift_plate_widths,
        source_food_yaw='Principal long axis aligned with spoon bowl',
        food_seating_degrees=angles.tolist(),
        food_seating='Small rigid rotation minimizing proxy-centroid elevation over a nonpenetrating bowl; static geometric hypothesis, not a friction simulation')
    return axes,rotation,destination,moved,settings,record


def contact_diagnostics(lower,spoon_info,food_center):
    axes=np.asarray(spoon_info['bowl_axes_camera']);q=lower@axes
    center=np.asarray(spoon_info['bowl_center_camera'])@axes;a,b=spoon_info['radius_ab']
    radial=((q[:,0]-center[0])/a)**2+((q[:,1]-center[1])/b)**2
    gaps=q[:,2]-center[2]-spoon_info['bowl_curvature_height']*radial
    inside=radial<1;near=inside&(gaps<=.01*(2*a))
    stability=None
    if near.sum()>=3:
        hull=ConvexHull(q[near,:2]);p=(food_center@axes)[:2]
        stability=bool(np.max(hull.equations[:,:2]@p+hull.equations[:,2])<=0)
    return dict(minimum_gap=float(gaps[inside].min()),median_gap=float(np.median(gaps[inside])),
        near_contact_fraction=float(near.mean()),near_contact_tolerance_over_bowl_length=.01,
        centroid_over_near_contact_hull=stability,underside_inside_bowl_fraction=float(inside.mean()),
        limitation='Proxy support diagnostic; centroid is not measured center of mass; no dynamic friction or generated-RGB contact guarantee')
