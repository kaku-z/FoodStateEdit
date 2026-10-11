"""One category policy shared by every input; no image-ID or coordinate table."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label


class OutsideScope(ValueError):
    pass


def compact_portion(mask):
    y,x=np.where(mask)
    if len(x)<128:return False
    eigen=np.linalg.eigvalsh(np.cov(np.c_[x,y].T))
    aspect=np.sqrt(eigen[-1]/max(eigen[0],1.))
    hull=cv2.convexHull(np.c_[x,y].astype(np.int32))
    solidity=len(x)/max(len(x),cv2.contourArea(hull))
    return aspect<=2.35 and solidity>=.86


def select_instance(masks,scores,plate,food,policy):
    h,w=plate.shape;plate_area=int(plate.sum())
    if plate_area<64:raise OutsideScope('No sufficiently visible plate boundary')
    # SAM plate may have food-shaped holes. Complete only its support envelope.
    yy,xx=np.where(plate);hull=cv2.convexHull(np.c_[xx,yy].astype(np.int32))
    envelope=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(envelope,hull,1)
    plate_area=int(envelope.sum())
    if plate_area<.1*h*w:raise OutsideScope('No sufficiently visible plate support envelope')
    plate_width=np.ptp(xx);rim=distance_transform_edt(envelope)
    records=[];candidates=[]
    confidence_floor=policy.get('min_instance_confidence',.45)
    if len(scores) and policy.get('allow_weak_observation',False) and max(scores)<confidence_floor:
        confidence_floor=.30
    for instance,(mask,confidence) in enumerate(zip(masks,scores)):
        if confidence<confidence_floor:continue
        ids,n=label(mask)
        for component in range(1,n+1):
            m=ids==component;area=int(m.sum())
            if area<64:continue
            y,x=np.where(m);length=max(np.ptp(x)+1,np.ptp(y)+1)
            contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            contour=max(contours,key=cv2.contourArea)
            solidity=area/max(area,cv2.contourArea(cv2.convexHull(contour)))
            ring=binary_dilation(m,iterations=max(3,round(.008*plate_width)))&~m
            crowding=float((ring&food).sum()/max(1,ring.sum()))
            fraction=area/plate_area
            reasons=[]
            if not policy['area_plate_range'][0]<=fraction<=policy['area_plate_range'][1]:reasons.append('portion area')
            if length>policy['max_length_plate_width']*plate_width:reasons.append('too long for shared spoon')
            if min(x.min(),y.min(),w-1-x.max(),h-1-y.max())<4:reasons.append('image clipped')
            if (envelope[m]>0).mean()<.98:reasons.append('outside plate')
            if solidity<.70:reasons.append('fragmented outline')
            if crowding>.40 and not policy.get('allow_touching',False):reasons.append('touching or occluded by other food')
            score=float(2*confidence+solidity-2*crowding-.3*abs(np.log(fraction/.02)))
            record=dict(instance=instance,component=component,pixels=area,area_plate_fraction=fraction,
                length_plate_width=float(length/plate_width),confidence=float(confidence),solidity=float(solidity),
                crowding=crowding,score=score,reasons=reasons)
            records.append(record)
            if not reasons:candidates.append((score,m,record))
    if not candidates and policy.get('allow_edge_cut',False):
        # Search half-plane caps on every observed instance. The operation is
        # explicitly a cut, not a claim that a whole isolated object was found.
        for instance,(mask,confidence) in enumerate(zip(masks,scores)):
            if confidence<confidence_floor:continue
            y,x=np.where(mask)
            if len(x)<128:continue
            points=np.c_[x,y];target=min(.014*plate_area,.32*len(x))
            if policy.get('compact_cut',False):
                # A shallow cap of a round patty becomes a long crescent on the
                # spoon. Search compact quarter portions for round instances.
                values=np.linalg.eigvalsh(np.cov(points.T))
                parent_aspect=np.sqrt(values[-1]/max(values[0],1.))
                center=np.median(points,axis=0);delta=points-center
                angles=np.arctan2(delta[:,1],delta[:,0])
                if parent_aspect<1.8:
                    for theta in np.linspace(0,2*np.pi,24,endpoint=False):
                        angle=np.arctan2(np.sin(angles-theta),np.cos(angles-theta))
                        keep=np.abs(angle)<=np.pi/4
                        cap=np.zeros_like(mask);cap[y[keep],x[keep]]=True
                        parts,count=label(cap)
                        if count>1:
                            sizes=np.bincount(parts.ravel());sizes[0]=0;cap=parts==sizes.argmax()
                        cy,cx=np.where(cap);area=len(cx)
                        if area<128 or not .006<=area/plate_area<=.028 or max(np.ptp(cx),np.ptp(cy))>.24*plate_width or not compact_portion(cap):continue
                        external=binary_dilation(cap,iterations=4)&~mask
                        crowding=float((external&food).sum()/max(1,external.sum()))
                        cutting=binary_dilation(cap,iterations=1)&mask&~cap
                        score=float(2*confidence-1.5*crowding-.4*cutting.sum()/np.sqrt(area)+.65)
                        record=dict(instance=instance,component=None,pixels=area,area_plate_fraction=area/plate_area,
                            confidence=float(confidence),crowding=crowding,score=score,reasons=[],action='edge_cut',
                            cut_geometry='compact_sector',cut_center=center.tolist(),cut_direction=float(theta),
                            cut_opening_degrees=90,parent_aspect=float(parent_aspect),parent_pixels=int(mask.sum()),
                            new_surface='Two inferred cut faces of a compact quarter portion; no observed interior ground truth')
                        candidates.append((score,cap,record))
            for theta in np.linspace(0,2*np.pi,24,endpoint=False):
                projection=points@np.array([np.cos(theta),np.sin(theta)])
                threshold=np.quantile(projection,1-target/len(x))
                cap=np.zeros_like(mask);keep=projection>=threshold;cap[y[keep],x[keep]]=True
                parts,count=label(cap)
                if count>1:
                    sizes=np.bincount(parts.ravel());sizes[0]=0;cap=parts==sizes.argmax()
                cy,cx=np.where(cap);area=len(cx)
                if area<128 or max(np.ptp(cx),np.ptp(cy))>.24*plate_width:continue
                if policy.get('compact_cut',False) and not compact_portion(cap):continue
                external=binary_dilation(cap,iterations=4)&~mask
                crowding=float((external&food).sum()/max(1,external.sum()))
                cutting=binary_dilation(cap,iterations=1)&mask&~cap
                score=float(2*confidence-1.5*crowding-.4*cutting.sum()/max(1,np.sqrt(area)))
                record=dict(instance=instance,component=None,pixels=area,area_plate_fraction=area/plate_area,
                    confidence=float(confidence),crowding=crowding,score=score,reasons=[],
                    action='edge_cut',cut_normal=[float(np.cos(theta)),float(np.sin(theta))],
                    cut_threshold=float(threshold),parent_pixels=int(mask.sum()),
                    new_surface='Unobserved interior; inferred appearance, not recovered from the input')
                candidates.append((score,cap,record))
            if policy.get('compact_cut',False):
                # Occluded patties can have crescent-shaped visible masks. A
                # spoon-sized round cut at their exposed boundary yields a
                # compact bite without treating the entire crescent as a solid.
                center=np.median(points,axis=0)
                for theta in np.linspace(0,2*np.pi,24,endpoint=False):
                    direction=np.array([np.cos(theta),np.sin(theta)])
                    outer=points[np.argmax((points-center)@direction)]
                    for scale in [.65,.85,1.05]:
                        radius=np.sqrt(target/np.pi)*scale;origin=outer-.35*radius*direction
                        keep=((points-origin)**2).sum(-1)<=radius*radius
                        cap=np.zeros_like(mask);cap[y[keep],x[keep]]=True
                        parts,count=label(cap)
                        if count>1:
                            sizes=np.bincount(parts.ravel());sizes[0]=0;cap=parts==sizes.argmax()
                        if not compact_portion(cap):continue
                        area=int(cap.sum());cy,cx=np.where(cap)
                        if max(np.ptp(cx),np.ptp(cy))>.24*plate_width:continue
                        external=binary_dilation(cap,iterations=4)&~mask
                        crowding=float((external&food).sum()/max(1,external.sum()))
                        cutting=binary_dilation(cap,iterations=1)&mask&~cap
                        score=float(2*confidence-1.5*crowding-.4*cutting.sum()/np.sqrt(area)-.2*abs(np.log(area/target)))
                        record=dict(instance=instance,component=None,pixels=area,area_plate_fraction=area/plate_area,
                            confidence=float(confidence),crowding=crowding,score=score,reasons=[],action='edge_cut',
                            cut_geometry='spoon_round_boundary',cut_center=origin.tolist(),cut_radius_pixels=float(radius),
                            parent_pixels=int(mask.sum()),new_surface='Inferred cooked interior along the round boundary cut')
                        candidates.append((score,cap,record))
    if not candidates:
        return None,dict(status='outside_scope',reason='No complete isolated portion fits shared category limits',candidates=records)
    _,selected,best=max(candidates,key=lambda x:x[0])
    return selected,dict(status='selected',action=best.get('action','whole_instance'),confidence_floor=confidence_floor,
        weak_observation=confidence_floor<.45,chosen=best,candidates=records,
        selection='SAM instances and connected components; size, completeness, isolation; no manual coordinates')


def solve_scene_pose(bite,center,axes,plate,K,w,h,width,frame_function,food,selected,policy):
    from rigid_bite_pose import solve_pose
    retained=food&~binary_dilation(selected,iterations=2)
    candidates=[]
    bowl_radius=.12
    seating_cache={}
    if policy.get('adaptive_bowl'):
        local=bite['low']@axes
        bowl_radius=float(np.clip(.7*max(np.ptp(local[:,:2],axis=0))/width,.08,.12))
    pitches=policy.get('pitch_candidates',[policy['pitch']])
    if policy.get('material'):pitches=sorted(set(pitches+[-24,-14,0]))
    for heading in policy['headings']:
        for pitch in pitches:
            for grip_y in policy['grip_y']:
                result=solve_pose(bite,center,axes,plate,K,w,h,width,heading,pitch,frame_function,
                    policy['lift_plate_widths'],policy['bowl_aspect'],grip_uv=(1.035 if heading<90 else -.035,grip_y),bowl_radius_plate=bowl_radius,seating_cache=seating_cache)
                pose,rot,destination,_,settings,record=result
                facing=float(-pose[:,2]@destination/np.linalg.norm(destination))
                if policy.get('material') and facing<.18:continue
                vertices=(bite['complete'].vertices-center)@rot.T+destination
                if vertices[:,2].min()<=0 or record.get('grasp_camera_depth',1)<=0:continue
                q=vertices@K.T;uv=q[:,:2]/q[:,2:]
                moved=(bite['low']-center)@rot.T+destination
                local=moved@pose;xy=local[:,:2].mean(0)
                radius=settings['bowl_radius'];minor=radius/policy['bowl_aspect'];curvature=.18*minor
                radial=((local[:,0]-xy[0])/radius)**2+((local[:,1]-xy[1])/minor)**2
                bowl_floor=np.min(local[radial<1,2]-curvature*radial[radial<1])
                theta=np.linspace(0,2*np.pi,96,endpoint=False)
                rim=np.c_[xy[0]+radius*np.cos(theta),xy[1]+minor*np.sin(theta),np.full(96,bowl_floor+curvature)]@pose.T
                rim_projected=rim@K.T;rim_uv=rim_projected[:,:2]/rim_projected[:,2:]
                head_uv=np.r_[uv,rim_uv]
                head_margin=float(min(head_uv[:,0].min(),w-head_uv[:,0].max(),head_uv[:,1].min(),h-head_uv[:,1].max()))
                target=np.zeros((h,w),np.uint8);hull=cv2.convexHull(np.rint(uv).astype(np.int32))
                cv2.fillConvexPoly(target,hull,1)
                margin=float(min(uv[:,0].min(),w-uv[:,0].max(),uv[:,1].min(),h-uv[:,1].max()))
                area=max(1,target.sum());overlap=float((target.astype(bool)&retained).sum()/area)
                source_overlap=float((target.astype(bool)&selected).sum()/max(1,selected.sum()))
                # A projected bowl/handle corridor also avoids obscuring remaining food.
                path=np.zeros((h,w),np.uint8);start=tuple(np.rint(np.array(record['target_uv'])*[w,h]).astype(int))
                end=tuple(np.rint(np.array(record['grasp_projected_uv'])*[w,h]).astype(int))
                cv2.line(path,start,end,1,max(3,round(.016*w)))
                path_overlap=float((path.astype(bool)&retained).sum()/max(1,path.sum()))
                safe_margin=policy.get('head_frame_margin',.035)*min(w,h)
                energy=4*overlap+3*source_overlap+path_overlap+20*max(0,safe_margin-head_margin)/safe_margin+record['grasp_reprojection_error_pixels']/30
                if policy.get('adaptive_pose'):energy+=30*max(0,.72-record['grasp_depth_over_head'])
                record['search']=dict(energy=float(energy),retained_food_overlap=overlap,source_overlap=source_overlap,
                    bowl_facing_camera=facing,
                    handle_food_overlap=path_overlap,food_frame_margin_pixels=margin,head_frame_margin_pixels=head_margin,
                    requested_head_margin_pixels=safe_margin,heading=heading,grip_y=grip_y,pitch=pitch)
                candidates.append((energy,result))
    if not candidates:raise OutsideScope('No camera-front spoon pose fits the observed support geometry')
    _,best=min(candidates,key=lambda x:x[0]);best[-1]['candidates']=[r[-1]['search'] for _,r in candidates]
    best[-1]['selection']='Shared finite pose search scored on input masks; no case-specific destination'
    return best


def read_policy(path):
    return json.loads(Path(path).read_text())
