"""Choose a force-supported native wrist arc by visible two-sided contact."""
from pinch_approach import (argparse,perf_counter,OUT,np,cv2,save,sha,read,
                            prepare,previous,H,MU,BUDGET,STEP,qmc)
from pinch_approach_motion import reconstruct,verify
from pinch_approach_entry import bind
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from foodstateedit.utensils.natural_motion import apply,project
from foodstateedit.utensils.wrist_lift import acquired,arcs,minimum_margin,unit
from foodstateedit.utensils.apparent_contact import tolerance
from foodstateedit.utensils.equilibrium_pinch import interface
from foodstateedit.utensils.continuous_carry import carry
from foodstateedit.utensils.swept_pinch import axes
from foodstateedit.utensils.support_wrench import contact_demand
from foodstateedit.video.contour_render import raster_depth_normal
from force_balance import _beta,cone_for_grasp
from force_geometry import _right_margin
from force_motion import support,poses,finish,along_path,check_exit


def options(d,data,distance,patches):
    """Use joint_camera's same Sobol endpoints, reach, clearances and effort function."""
    P,M,X0,A,B,head,g,mesh = data
    cam,K,W,n = d.cam,d.K,d.W,d.n
    target = cam['target']
    radius = np.sqrt(target.sum()/np.pi)
    initial = P[:3,:3]
    hand0 = initial@g
    back = unit(hand0-n*(n@hand0))
    start = project(X0,K)
    u = qmc.Sobol(6,seed=37).random_base2(16)
    a = u[:,0]*2*np.pi
    length = 2.05*radius+(220.-2.05*radius)*u[:,1]
    goal = start+length[:,None]*np.c_[np.cos(a),np.sin(a)]
    h = .215+.12*u[:,2]
    yaw = (u[:,3]-.5)*80.
    pitch = -25.+30.*u[:,4]
    roll = (u[:,5]*2.-1.)*38.
    R = Rotation.from_rotvec(np.deg2rad(yaw)[:,None]*n).as_matrix()@initial
    R = R@Rotation.from_euler('YX',np.c_[pitch,roll],degrees=True).as_matrix()
    rays = np.c_[goal,np.ones(len(h))]@np.linalg.inv(K).T
    assert (rays@n).max()<0.
    X = rays*((X0@n+h)/(rays@n))[:,None]
    pull = X+R@g-X0-hand0
    out = pull@back
    ok = (np.linalg.norm(pull,axis=1)<.53)&(pull@n>.02)&(out>.015)&(np.linalg.norm(X-X0,axis=1)<.50)
    ok &= np.all((goal>18.)&(goal<[622.,462.]),axis=1)
    tool = mesh['vertices']/W-A
    hull = tool[ConvexHull(tool).vertices]
    face = B[ConvexHull(B).vertices]
    work = np.vstack([face,head])
    ids = np.flatnonzero(ok)
    ids = ids[(R[ids,2,:]@hull.T).min(1)+X[ids,2]>.05]
    assert len(ids)
    handles = axes(mesh,W)-A
    segment = handles.reshape(-1,3)@R[ids].transpose(0,2,1)+X[ids,None]
    ids = ids[_right_margin(K,segment)>0.]
    assert len(ids)
    sdf = cv2.distanceTransform((~target).astype('uint8'),2,5)
    pool = []
    for j in range(0,len(ids),384):
        z = ids[j:j+384]
        screen = project(work@R[z].transpose(0,2,1)+X[z,None],K)
        margin = minimum_margin(screen,640,480)
        locs = np.flatnonzero(margin>=18.)
        i = z[locs]
        x,y = screen[locs].astype(int).transpose(2,0,1)
        off = sdf[y,x].min(1)
        behind = (distance[y[:,:len(face)],x[:,:len(face)]]<1.5).mean(1)
        effort = .13*(yaw[i]/30.)**2+.10*(roll[i]/38.)**2+.1*((pitch[i]+10.)/30.)**2
        cost = (1.9*behind+.13*((h[i]-.29)/.046)**2+.12*((length[i]-150)/80.)**2+effort
               +.25*np.maximum(0.,1.-margin[locs]/56.)+.4*np.maximum(0.,1.-off/radius)
               +.22*np.maximum(0.,1.-out[i]/.125)+.18*np.sin(a[i])+.13*(1.-np.cos(a[i])))
        # For spherical tips, projected overlap increases with the component
        # of the inward contact normal along the local ray. Rank only, then
        # evaluate the actual triangles and two independent projected margins.
        normals = np.array([unit(norm.mean(0)) for pts,norm in patches])
        centres = np.array([pts.mean(0) for pts,norm in patches])-A
        ray = centres+np.einsum('ni,nij->nj',X[i],R[i])[:,None]
        ray /= np.linalg.norm(ray,axis=2,keepdims=True)
        inclin = np.abs((ray*normals).sum(2))
        benefit = np.minimum(inclin[:,0],inclin[:,1])+.35*inclin[:,0]
        pool.extend((float(e-2.8*b),float(e),int(ii),float(m)) for ii,m,e,gap,b in
                    zip(i,margin[locs],cost,off,benefit,strict=True) if gap>3.)
    assert pool
    for lower,effort,i,margin in sorted(pool):
        f = raster_depth_normal(X[i]+B@R[i].T,cam['food']['faces'],K,640,480)[0]
        t = raster_depth_normal(X[i]+tool@R[i].T,mesh['faces'],K,640,480)[0]
        if np.isfinite(np.minimum(f,t)[target]).any():
            continue
        visible = float((f<t).sum()/np.isfinite(f).sum())
        if visible<.54:
            continue
        record = dict(heading_deg=float(yaw[i]),roll_deg=float(roll[i]),pitch_change_deg=float(pitch[i]),
              height=float(h[i]),goal=goal[i].tolist(),margin_px=margin,visibility=visible,
              withdrawal=float(out[i]),feasible_hull=len(pool),cost=effort+.55*(1.-visible),
              endpoint_id=i,predicted_score=lower)
        yield X[i],R[i],record


def inspect(d,geometry,held,row,distance,k):
    cam = d.cam
    preview = carry(cam,lambda t:held)
    evidence = interface(cam,[preview(i/2.) for i in range(30,65,4)])
    if evidence['minimum']<=0.:
        print('hidden in preview',row['id'])
        return []
    data = acquired(cam,*held)
    C,patches,G = cone_for_grasp(d,held)
    choices = []
    assessed = 0
    for j,(X,R,record) in enumerate(options(d,data,distance,patches)):
        if j>=200 or assessed>=k:
            break
        beta_end = _beta(G,np.r_[d.n@R,np.zeros(3)])
        if beta_end<=1./BUDGET:
            continue
        for path,detail in arcs(cam,data,X,R,record):
            states,tool,P,M = poses(path)
            depth = (tool['vertices']@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3])[:,:,2].min()/d.W
            if depth<=.05 or check_exit(d,path)<=0.:
                break
            assessed += 1
            _,demand,_ = contact_demand(cam,tool,P,M,.25,thin=13)
            coarse = [_beta(G,b) for b in demand[[4,10,16,22,28]]]
            if min(coarse)<=1./BUDGET:
                break
            sampled = tolerance(cam,states[::4])
            if sampled['minimum']<=0.:
                break
            signal = np.array(sampled['length']).min(1)
            reserve = np.array(sampled['clearance_px']).min(1)
            score = signal.mean()+.65*reserve.mean()+.45*signal.min()-.26*detail['cost']
            meta = dict(id=row['id'],endpoint=detail,score=float(score),coarse_beta=coarse,
                        end_beta=beta_end,preview_visibility=evidence['minimum'],
                        sampled_length=signal.tolist(),sampled_margin_px=reserve.tolist())
            choices.append((score,meta,path,row,geometry,evidence))
            break
    print('assessed',row['id'],assessed,'viable',len(choices),'elapsed',perf_counter()-d.start)
    if choices:
        best = max(choices,key=lambda a:a[0])[1]
        print('leading view',best['endpoint']['endpoint_id'],'score',best['score'],
              'length',np.round(best['sampled_length'],2),'margin',best['sampled_margin_px'])
    return choices


def confirm(d,choice,folder):
    score,meta,path,row,geometry,evidence = choice
    name = row['id']+'_'+str(meta['endpoint']['endpoint_id'])
    rods = axes(path(15.)[0],d.W)
    obstacle = min(d.test(path(t)[1],rods).min() for t in np.linspace(15.,32.,545))
    if obstacle<=0.:
        print('blocked',name,obstacle)
        return None
    edge = check_exit(d,path)
    assert edge>0.
    record = dict(meta['endpoint'],minimum_exit_gap_px=along_path(d.cam,path))
    cert,states,tool,P,M = support(d,path)
    actual = tolerance(d.cam,states)
    report = dict(name=name,static=row,flight=meta,certificate=cert,visibility=actual,
                  air_neighbour_gap_W=float(obstacle),exit_margin_px=edge)
    save(folder/(name+'.json'),report)
    if cert['infeasible'] or cert['radius_W']<=0. or actual['minimum']<=0.:
        print('rejected',name,cert['infeasible'],actual['minimum'])
        return None
    length = np.array(actual['length']).min(1)
    margin = np.array(actual['clearance_px']).min(1)
    merit = (length.mean()+.65*margin.mean()+.45*length.min()-.26*record['cost']
             +110.*cert['radius_W']+.75*(1./cert['peak_required_normal_mg']-.2))
    record['mean_weaker_clearance_px'] = float(margin.mean())
    record['mean_shorter_diameters'] = float(length.mean())
    print('full',name,'merit',merit,'mean length',length.mean(),'min length',length.min(),
          'mean margin',margin.mean(),'peak mg',cert['peak_required_normal_mg'],
          'radius',cert['radius_W'],'elapsed',perf_counter()-d.start)
    plan = path,record,cert,evidence,actual
    return merit,row,geometry,plan


def run(scene,tag,parent,quota,k,verification_count):
    folder,keys,x,d,distance = prepare(scene,tag)
    rows = previous(folder,keys,parent)
    eligible = [r for r in rows if 'radius_W' in r and r['radius_W']>0.]
    assert eligible
    source = OUT/parent/folder.name
    save(folder/'geometry_source.json',dict(parent=parent,quota=quota,arcs_per_grasp=k,
         verification_count=verification_count,sha256=sha(source/'ranked.json'),
         settings=read(source/'settings.json')))
    flights = folder/'flights'
    flights.mkdir()
    def utility(r):
        return (r['visible_at_pressure']+2.*r['beta']+110.*r['radius_W']
                +55.*min(.003,r['closing_clearance_W']))
    anchors = []
    trials = []
    for row in sorted(eligible,key=utility,reverse=True):
        q = np.array(row['q'])
        if any(np.linalg.norm((q-z)/STEP)<.58 for z in anchors):
            continue
        geometry,held = reconstruct(d,row)
        options_for_row = inspect(d,geometry,held,row,distance,k)
        if options_for_row:
            anchors.append(q)
            trials.extend(options_for_row)
        if len(anchors)==quota:
            break
    save(folder/'flight_summary.json',[a[1] for a in trials])
    ranked = []
    for choice in sorted(trials,key=lambda a:-a[0])[:verification_count]:
        result = confirm(d,choice,flights)
        if result is not None:
            ranked.append(result)
    rejected = []
    for merit,row,geometry,plan in sorted(ranked,key=lambda z:-z[0]):
        insertion,stats = bind(d,geometry,row,plan)
        if insertion is None:
            rejected.append(dict(id=row['id'],**stats))
            print('entry rejected',row['id'],stats)
            continue
        save(folder/'entry_rejections.json',rejected)
        finish(folder,keys,x,d,row,geometry,plan,insertion,stats)
        verify(folder,scene,x)
        return
    save(folder/'result.json',dict(status='rejected',successful_flights=len(ranked),
         entry_rejections=rejected,elapsed=perf_counter()-d.start))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','pineapple','broccoli'))
    p.add_argument('tag')
    p.add_argument('--parent',required=True)
    p.add_argument('--quota',type=int,default=4)
    p.add_argument('--arcs',type=int,default=16)
    p.add_argument('--verify',type=int,default=6)
    args = p.parse_args()
    run(args.scene,args.tag,args.parent,args.quota,args.arcs,args.verify)
