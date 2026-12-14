"""Apply the published ray-separation objective to the delayed, bent fork lift."""
from entry_analyze import (OUT,SRC,np,sys,cv2,prepare,save,load,read,sha,DT,apply,project,
                           Obstacles,raster_depth_normal)
from entry_lift import ClearLift
from entry_choices import MARGIN
from ray_lift import smooth,lift_basis,ray_system,trials,source_rays,solid_center,Rotation
from solve_ray_motion import (T35,T61,motion_state,movement,reach_points,minimum_margin,
                              ConvexHull,calibrated_scene,forged_fork)
from scipy.interpolate import BPoly
from collections import Counter

LIMIT = 20.


def curve(cam,m,rec):
    """Reconstitute ClearLift with the observed binding, not an undelayed arc.

    Keep the whole f30 exposure fixed. Join the angular compensation to the
    ray_lift quintic at f31 with a C2 Hermite bridge. All 30 optimization
    samples retain ray_lift's exact basis and its analytic Jacobian.
    """
    P,M = [m[k][30:] for k in ('poses_camera','material_poses_camera')]
    link = np.linalg.solve(P[0],M[0])
    assert P.shape==M.shape==(35,4,4) and np.max(abs(P@link-M))<1.e-8
    C = solid_center(cam['food'])
    H = link[:3,:3]@C+link[:3,3]
    X = P[:,:3,:3]@H+P[:,:3,3]
    R0 = P[0,:3,:3]
    spin = Rotation.from_matrix(P[-1,:3,:3]@R0.T).as_rotvec()
    n = cam['axes'][:,2]
    height = (X[-1]-X[0])@n
    assert abs(height/cam['W']-rec['height'])<1.e-10
    up = height*n
    side = X[-1]-X[0]-up
    lag,detour = rec['delay_fraction'],rec['camera_fraction']
    assert 0<=lag<1 and 0<=detour<=1
    bend = detour*height*(X[0]/(X[0]@n)-n)
    a,b,c = rec['offsets']
    start,join = DT/15.,1./30.
    slope = 30.*join**2*(1.-join)**2
    accel = 60.*join*(1.-join)*(1.-2.*join)
    bridge = BPoly.from_derivatives([start,join],[[0.,0.,0.],[smooth(join),slope,accel]])
    assert np.all(bridge.derivative().c>=-1.e-12)
    def weight(u):
        return np.where(u<=start,0.,np.where(u<join,bridge(np.clip(u,start,join)),smooth(u)))
    samples = np.arange(1,31)/30.
    assert np.array_equal(weight(samples),smooth(samples))
    def at(u,theta):
        u = np.atleast_1d(u)
        assert u.ndim==1 and np.all((u>=0)&(u<=1)) and theta.shape==(3,)
        z = np.clip((u-lag)/(1.-lag),0.,1.)
        r,k = smooth(z),lift_basis(z)
        rise = smooth(u)+a*lift_basis(u)
        pos = X[0]+np.outer(rise,up+bend)+np.outer(r+b*k,side-bend)
        R = Rotation.from_rotvec(np.outer(r+c*k,spin)).as_matrix()@R0
        R = R@Rotation.from_rotvec(np.outer(weight(u),theta)).as_matrix()
        Q = np.tile(np.eye(4),(len(u),1,1))
        Q[:,:3,:3] = R
        Q[:,:3,3] = pos-R@H
        return Q,Q@link,pos
    p,v,_ = at(T35,np.zeros(3))
    errors = dict(poses=float(np.abs(p-P).max()),material=float(np.abs(v-M).max()))
    assert max(errors.values())<1.e-10,errors
    print('delayed lift reproduction',errors,flush=True)
    return at,errors


def width(mask):
    y,x = np.nonzero(mask)
    assert len(y)>50
    dots = np.column_stack([x,y]).astype(float)
    dots -= dots.mean(0)
    minor,major = 4.*np.sqrt(np.linalg.eigvalsh(dots.T@dots/len(y)))
    return dict(pixels=int(len(y)),minor_px=float(minor),major_px=float(major),aspect=float(minor/major))


def solid_axes(food):
    """Exact mass covariance using signed tetrahedra with a local origin."""
    v,f = food['vertices_source'],food['faces']
    C = solid_center(food)
    tet = (v-C)[f]
    dv = np.linalg.det(tet)/6.
    assert abs(dv.sum())>1.e-12
    mass = dv/dv.sum()
    v3 = tet.sum(1)
    assert np.linalg.norm(mass@v3/4.)<1.e-7
    terms = tet.transpose(0,2,1)@tet+v3[:,:,None]*v3[:,None,:]
    cov = np.sum(terms*mass[:,None,None],axis=0)/20.
    eig,R = np.linalg.eigh(cov)
    assert eig.min()>0. and np.allclose(R.T@R,np.eye(3))
    return C,R,eig


def profile(cam,tool,P,M):
    food,K,W = cam['food'],cam['K'],cam['W']
    C,R,eig = solid_axes(food)
    a,b,w = source_rays(food,K)
    delta = (a-b)@cam['axes'][:,2]/W
    frames = []
    v,V = food['vertices_source'],tool['vertices']
    for i,(p,m) in enumerate(zip(P,M,strict=True)):
        moved = apply(m,v)
        z_obs,z_other = [raster_depth_normal(moved,food['faces'][mask],K,640,480)[0]
                         for mask in (food['observed_faces'],~food['observed_faces'])]
        zf = np.minimum(z_obs,z_other)
        zt = raster_depth_normal(apply(p,V),tool['faces'],K,640,480)[0]
        visible = (zf<zt)&(zf<=cam['bg_depth']+.001*W)
        body = np.isfinite(zf)
        center = apply(m,C)
        narrow = m[:3,:3]@R[:,0]
        cos = abs(center@narrow)/(np.linalg.norm(center)*np.linalg.norm(narrow))
        view = np.rad2deg(np.arccos(np.clip(cos,0.,1.)))
        d = width(body)
        frames.append(dict(frame=i+30,full=d,visible=width(visible),
              thin_axis_angle_deg=float(view),center_z=float(center[2]),
              depth_corrected_minor_W=float(d['minor_px']*center[2]/K[0,0]/W),
              depth_corrected_area_W2=float(d['pixels']*center[2]**2/K[0,0]/K[1,1]/W**2),
              observed_body_fraction=float((body&(z_obs<=z_other)).sum()/body.sum()),
              visible_fraction=float(visible.sum()/body.sum())))
    return dict(solid_std_W=(np.sqrt(eig)/W).tolist(),extents_W=(np.ptp((v-C)@R,axis=0)/W).tolist(),
                mean_ray_height_W=float(delta@w),max_ray_height_W=float(delta.max()),rows=frames)


def optimizer(cam,tool,path,rec,folder,errors):
    """The same fork thresholds and direction ordering as solve_ray_motion.solve."""
    n,K,W,F = cam['axes'][:,2],cam['K'],cam['W'],cam['food']
    assert cam['kind']=='fork'
    q,G,g,score = ray_system(cam,path)
    before = score(np.zeros(3))
    P0,M0,C0 = path(T61,np.zeros(3))
    baseline = movement(P0,W)
    H,V = reach_points('fork',tool,W),tool['vertices']
    v = F['vertices_source']
    hull,T = v[ConvexHull(v).vertices],V[ConvexHull(V).vertices]
    rod = np.array([[-.18,0.,.01],[-.62,0.,.04]])
    def transform(P,local):
        return local@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3]
    def visible(P,M):
        f = raster_depth_normal(apply(M,v),F['faces'],K,640,480)[0]
        t = raster_depth_normal(apply(P,V),tool['faces'],K,640,480)[0]
        assert np.isfinite(f).any() and np.isfinite(t).any()
        return float((f<t).sum()/np.isfinite(f).sum()),int(np.isfinite(np.minimum(f,t))[cam['target']].sum())
    vis0,left = visible(P0[-1],M0[-1])
    assert left==0 and abs(vis0-rec['visibility'])<.002
    wrist = P0[0,:3,:3]@np.array([-.45,0.,.03])+P0[0,:3,3]/W
    back = wrist-C0[0]/W
    back -= n*(back@n)
    back /= np.linalg.norm(back)
    settings = dict(q=q.tolist(),G=G.tolist(),g=g.tolist(),pre=before,old_motion=baseline,
                    old_visibility=vis0,limit_deg=LIMIT,reproduction=errors)
    save(folder/'tangent.json',settings)
    candidates = trials(q,G,g,np.deg2rad(LIMIT))
    assert np.linalg.norm(candidates,axis=1).max()<=np.deg2rad(LIMIT)+1e-12
    def test(theta):
        P,M,C = path(T61,theta)
        assert np.array_equal(C,C0)
        effort = movement(P,W)
        if effort['wrist_jerk']>1.25*baseline['wrist_jerk'] or effort['angular_peak']>1.15*baseline['angular_peak']:
            return 'jerk'
        pull = P[-1,:3,:3]@np.array([-.45,0.,.03])+P[-1,:3,3]/W-wrist
        if not (np.linalg.norm(pull)<.53 and pull@n>.02 and pull@back>.015):
            return 'reach'
        a,b = project(transform(P,rod*W)[-1],K)
        if b[0]<=644 or b[0]<=a[0]:
            return 'handle'
        y = a[1]+(640-a[0])*(b[1]-a[1])/(b[0]-a[0])
        if y<=22. or y>=458.:
            return 'exit'
        head,item,full = transform(P,H),transform(M,hull),transform(P,T)
        if full[...,2].min()<=.05*W or ((full-cam['origin'])@n).min()<=0 or ((item-cam['origin'])@n).min()<-1.e-7*W:
            return 'clearance'
        margin = minimum_margin(project(np.concatenate([item,head],axis=1),K),640,480)
        if margin.min()<17. or margin[-1]<18.:
            return 'framing'
        vis,left = visible(P[-1],M[-1])
        if left or vis<max(.54,vis0-.025):
            return 'visibility'
        after = score(theta)
        if after['cost']>=before['cost'] or after['end_px']>=before['end_px']:
            return 'actual cost'
        return dict(post=after,visibility=vis,margin_px=float(margin.min()),end_margin_px=float(margin[-1]),
                    motion=effort,angle_deg=float(np.rad2deg(np.linalg.norm(theta))),theta=theta.tolist(),
                    end_exit_y_px=float(y),end_handle_x_px=float(b[0]),withdrawal=float(pull@back))
    return candidates,test,settings


def screen(cam,tool,path,rec,folder,errors):
    candidates,test,settings = optimizer(cam,tool,path,rec,folder,errors)
    bad = Counter()
    for i,theta in enumerate(candidates):
        result = test(theta)
        if isinstance(result,dict):
            return dict(result,**settings,rejected=dict(bad),rank=i,candidates=len(candidates))
        bad[result]+=1
    save(folder/'rejected.json',dict(bad))
    raise RuntimeError(('no feasible descending wrist action',dict(bad)))


def setup(src,base,out):
    keys,x,s,target = prepare(src,'fork',out)
    info = read(base/'complete.json')
    assert info['request']==keys and info['tool']=='fork'
    assert info['control_sha256']==sha(base/'control.npz')
    assert read(base/'verified.json')['motion_sha256']==sha(base/'motion.npz')
    cam = calibrated_scene(s,dict(target=target),x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    m,rec = load(base/'motion.npz'),read(base/'withdraw.json')
    tool = motion_state(m,30)[0]
    mesh,normals = forged_fork(cam['W'],s['fork_tips'])
    assert all(np.array_equal(mesh[k],tool[k]) for k in ('vertices','faces'))
    cam['mesh'],cam['tool_normals'] = mesh,normals
    return keys,x,s,cam,m,rec,tool


def inspect(cam,tool,m,rec,out):
    path,errors = curve(cam,m,rec)
    pre = profile(cam,tool,*path(T35,np.zeros(3))[:2])
    save(out/'shape_before.json',pre)
    result = screen(cam,tool,path,rec,out,errors)
    save(out/'rotation.json',result)
    theta = np.array(result['theta'])
    after = profile(cam,tool,*path(T35,theta)[:2])
    save(out/'shape_after.json',after)
    print('angles',result['angle_deg'],'rank',result['rank'],'RMS',result['pre']['rms_px'],result['post']['rms_px'],
          'end',result['pre']['end_px'],result['post']['end_px'],flush=True)
    print('shape',pre['extents_W'],pre['solid_std_W'],flush=True)
    for j in (0,15,20,25,30):
        print(j+30,'aspect',*[round(x['rows'][j]['full']['aspect'],3) for x in (pre,after)],
              'width',*[round(x['rows'][j]['full']['minor_px'],2) for x in (pre,after)],
              'observed',*[round(x['rows'][j]['observed_body_fraction'],3) for x in (pre,after)],flush=True)
    return path,result


if __name__=='__main__':
    assert len(sys.argv)==4 and all(t.isalnum() for t in sys.argv[1:])
    key = sys.argv[3]+'_fork'
    src,base,out = SRC/sys.argv[3],OUT/sys.argv[1]/key,OUT/sys.argv[2]/key
    _,_,_,cam,m,rec,tool = setup(src,base,out)
    inspect(cam,tool,m,rec,out)
