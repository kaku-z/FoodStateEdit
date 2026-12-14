"""Screen the original fork grasps for a clear measured-column swept stroke."""
from entry_analyze import (T, OUT,SRC,np,sys,prepare,save,read,transfer,camera_model,Obstacles,apply,project)
from foodstateedit.utensils.projected_pickup import pose,tool_axes,cross_edge,unit,occlusion
from foodstateedit.utensils.formed_steel import forged_fork
from foodstateedit.utensils.prong_sections import prong_profile
from foodstateedit.utensils.camera_carry import reach_points,minimum_margin
from foodstateedit.utensils.vertical_clearance import edges
from foodstateedit.utensils.transfer_path import entering,visible_transfer,smooth

# Distance here is along the plate normal. This is an added geometric condition,
# independent of the camera-z tolerance used by the unmodified renderer.
MARGIN = .001


def choices(s):
    """Fork-only transcription of projected_pickup.grasp(check_stroke=True).
    Keep the entire candidate ordering for later physical exclusion. No data keys.
    """
    assert s['kind']=='fork'
    state,W,F = s['state'],s['W'],s['model']
    mesh,tips = s['mesh'],s['fork_tips']
    K,Tp,depth = state['intrinsics'],state['T_plate'],state['after_depth']
    h,w = depth.shape
    n,o = Tp[:3,2],Tp[:3,3]
    mid = np.median(F['underside_source'],axis=0)
    mid -= n*((mid-o)@n)
    work = reach_points('fork',forged_fork(W,tips)[0],W)
    thickness = np.quantile((F['top_source']-o)@n/W,.75)
    assert 0<thickness<.5
    levels = np.unique(np.r_[(.004,.008,.012),thickness*np.array([.27,.5,.69,.82])])
    candidates = []
    for yaw in range(-54,61,6):
        for pitch in (24,32,44,54,64):
            R = tool_axes(n,yaw,pitch)
            heel = mid-.75*W*R[:,0]
            if heel[2]<=.04*W or project(heel,K)[0]<=project(mid,K)[0]:
                continue
            edge = cross_edge(pose(R,mid),K,w)
            if not .07*h<edge<.94*h:
                continue
            cost = .17*abs(yaw-24)/60+.16*abs(edge/h-.65)
            local = (F['vertices_source']-mid)@R/W
            for lateral in np.linspace(-.025,.025,7):
                for inset in levels:
                    for forward in (0.,.012,.024):
                        offset = lateral*R[:,1]+inset*n+forward*unit(R[:,0]-n*(n@R[:,0]))
                        C = pose(R,mid+W*offset)
                        if minimum_margin(project(apply(C,work),K),w,h)<18.*w/640:
                            continue
                        lengths,exits = prong_profile(local-offset@R,F['faces'],tips)
                        d = np.asarray(lengths)
                        if np.min(exits)<=.075 or d.max()>=.075 or (d>=.015).sum()<2:
                            continue
                        shaft = apply(C,mesh['vertices'])
                        if np.min((shaft-o)@n)<.0004*W:
                            continue
                        collision = occlusion(shaft,depth,K,W)
                        penalty = 6*collision+np.linalg.norm(offset)*3-.20*(d>=.015).sum()-4*np.minimum(.030,d).sum()
                        geo = dict(yaw_deg=yaw,pitch_deg=pitch,lateral_W=float(lateral),
                                   inset_W=float(inset),forward_W=forward)
                        fit = dict(penetration_W=d.tolist(),collision=collision,grasp_cost=float(cost+penalty))
                        candidates.append((C,fit,geo))
    assert candidates
    for C,fit,geo in candidates:
        fit['feasible'] = len(candidates)
    return sorted(candidates,key=lambda item:item[1]['grasp_cost'])


def approach(s,candidate):
    """transfer_path.transfer, fork branch with a chosen eligible contact."""
    C,fit,geo = candidate
    state,W,d = s['state'],s['W'],s['distance_to_other']
    n,K = state['T_plate'][:3,2],state['intrinsics']
    h,w = d.shape
    assert .04*h<cross_edge(C,K,w)<.96*h
    P = np.repeat(np.eye(4)[None],33,axis=0)
    M,f = P.copy(),np.arange(33)
    P[9:15] = C
    P[9:15,:3,3] += (1-smooth((f[9:15]-9)/5))[:,None]*(-.075*W*C[:3,0])
    entering(P,9,'fork',K,n,W,w,h)
    carry,info = visible_transfer('fork',P[14],M[14],s['model']['vertices_source'],s['mesh'],state,W,d)
    P[15:32],P[32] = carry,carry[-1]
    binding = np.linalg.solve(P[14],M[14])
    M[15:] = P[15:]@binding
    assert np.allclose(P[15],P[14]) and np.allclose(np.linalg.solve(P[15:],M[15:]),binding)
    assert np.allclose(np.linalg.det(P[:,:3,:3]),1.,atol=1e-10,rtol=0)
    return dict(poses_camera=P,material_poses_camera=M,opening=np.zeros(33),load_attached=f>=15),dict(
        ready=9,locked=14,bind=15,finish=31,fit=fit,carry=info)


def extrude(mesh,W):
    """Prism faces give the full support envelope of each moving triangle
    through the continuous, straight stroke. Internal faces are harmless.
    """
    V,F = mesh['vertices'],mesh['faces']
    nv = len(V)
    j,k = edges(F).T
    strip = np.vstack([np.c_[j,k,k+nv],np.c_[j,k+nv,j+nv]])
    return dict(vertices=np.vstack([V,V-W*np.array([.075,0.,0.])]),
                faces=np.ascontiguousarray(np.vstack([F,F+nv,strip]),dtype=F.dtype))


def eligible(field,s,candidates,limit,*,outside=False):
    """Ordered tests with a witness for every veto."""
    steel = forged_fork(s['W'],s['fork_tips'])[0]
    sweep = extrude(steel,s['W'])
    retreat = np.eye(4)
    retreat[0,3] = -.075*s['W']
    rows = []
    accepted = []
    for rank,(C,fit,geo) in enumerate(candidates):
        row = dict(rank=rank,geometry=geo,fit=fit)
        rows.append(row)
        if outside:
            # A full tool may project inside the frame although the extrapolated
            # shaft still crosses its right edge. Test the actual handle end.
            world = apply(C,steel['vertices'])
            uv = project(world,field.cam['K'])
            end = steel['vertices'][:,0]<=-.749*s['W']
            assert end.any()
            tip = project(C[:3,3],field.cam['K'])
            heel = uv[end].mean(0)
            assert heel[0]>tip[0]
            y = tip[1]+(640.-tip[0])*(heel[1]-tip[1])/(heel[0]-tip[0])
            row['handle'] = dict(end_left_px=float(uv[end,0].min()),cross_y_px=float(y))
            if uv[end,0].min()<=644. or not 22.<y<458.:
                row['veto'] = 'handle inside picture or wrong exit'
                continue
        for key,mesh,P in [('ready',steel,C@retreat),('locked',steel,C),('entire',sweep,C)]:
            record = field.test(mesh,P,'depth')
            row[key] = record
            if record['plate_W']<=0. or (record['gap_W'] is not None and record['gap_W']<MARGIN):
                row['veto'] = key
                break
        else:
            row['nominal'] = field.test(sweep,C,'nominal')
            gap = row['nominal']['gap_W']
            if gap is not None and gap<MARGIN:
                row['veto'] = 'nominal'
                continue
            row['veto'] = None
            accepted.append(rank)
            print('clear stroke',rank,geo,row['entire']['gap_W'],flush=True)
            if len(accepted)==limit:
                break
        if (rank+1)%100==0:
            print('examined',rank+1,'accepted',len(accepted),flush=True)
    return rows,accepted


def original_match(s,ref,ref_fit):
    c = choices(s)
    first,fit = approach(s,c[0])
    assert fit==ref_fit,(fit,ref_fit)
    assert set(first)==set(ref) and all(np.array_equal(first[k],ref[k]) for k in ref)
    print('default exactly matched',len(c),c[0][2],flush=True)
    return c


def probe(src,out,limit):
    keys,x,s,target = prepare(src,'fork',out)
    ref,ref_fit = transfer(**s,check_stroke=True,placements=None)
    cam = camera_model(s,dict(target=target),ref,x['photo'],x['support'])
    field = Obstacles(cam,s)
    c = original_match(s,ref,ref_fit)
    rows,accepted = eligible(field,s,c,limit)
    save(out/'selection.json',dict(margin_W=MARGIN,candidates=len(c),screened=len(rows),
                                   accepted=accepted,attempts=rows))
    assert accepted
    tr,fit = approach(s,c[accepted[0]])
    save(out/'initial.json',fit)
    print('selected',accepted[0],fit,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==4 and all(arg.isalnum() for arg in sys.argv[1:])
    probe(SRC/sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'),int(sys.argv[3]))
