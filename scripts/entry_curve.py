"""Raise the entering fork above measured obstacles while retaining edge-crossing time."""
from entry_analyze import (OUT,SRC,np,sys,cv2,prepare,save,read,apply,project,withdraw,
                           audit_camera,exposures,validate,image_sample)
from entry_probe import changed_grasp
from entry_choices import MARGIN,reach_points,smooth
from foodstateedit.utensils.continuous_carry import pierce
from scipy.interpolate import BSpline
from scipy.optimize import minimize,LinearConstraint,brentq


def min_x(cam,motion,t):
    mesh,P,_ = motion(t)
    return float(np.min(project(apply(P,mesh['vertices']),cam['K'])[:,0]))


def elevation(cam,field,engage,out):
    """A normal displacement leaves every obstacle-column projection invariant.
    During edge crossing additionally keep the fork above all measured heights.
    """
    n,W,origin = cam['axes'][:,2],cam['W'],cam['origin']
    mesh = cam['mesh']
    head = reach_points('fork',mesh,W)
    width = cam['target'].shape[1]
    hmax = max(float(np.max(q[:,2])) for _,q in field.clouds.values())
    grid = np.linspace(0.,9.,9*72+1)
    rows = []
    for t in grid:
        _,P,M = engage(t)
        assert np.allclose(M,np.eye(4),atol=1e-12)
        a,b = [field.test(mesh,P,k) for k in ('depth','nominal')]
        assert a['plate_W']==b['plate_W']
        edge = np.max(project(apply(P,head),cam['K'])[:,0])>=width
        limits = [-r['gap_W'] for r in (a,b) if r['gap_W'] is not None]
        if edge:
            limits.append(hmax-a['plate_W'])
        need = max([0.]+[v+.004 for v in limits])
        rows.append(dict(t12=float(t),depth=a,nominal=b,edge=bool(edge),needed_W=float(need)))
    needed = np.array([r['needed_W'] for r in rows])
    assert rows[0]['edge'] and not rows[-1]['edge'] and needed[-1]==0
    # C2 cubic B-spline: constant extrapolated height at start, zero value and
    # derivatives at the axial stroke. Only nonnegative lifts are available.
    knots = np.r_[np.zeros(3),np.linspace(0.,9.,19),np.full(3,9.)]
    C = np.eye(len(knots)-4)[:,2:-3]
    C[:2,0] = 1.
    basis = BSpline(knots,C,3,extrapolate=False)
    A,D,L = [basis(grid,j) for j in (0,2,3)]
    Q = (A.T@A+.19*D.T@D+.026*L.T@L)/len(grid)
    def objective(c):
        return .5*c@Q@c,Q@c
    constraints = LinearConstraint(A[needed>0],needed[needed>0],np.inf)
    result = minimize(objective,np.zeros(C.shape[1]),jac=True,method='SLSQP',
                      bounds=[(0.,.24)]*C.shape[1],constraints=constraints,
                      options=dict(ftol=1.e-13,maxiter=300))
    save(out/'elevation.json',dict(knots=knots.tolist(),maximum_obstacle_W=hmax,
         coefficients_W=result.x.tolist(),peak_lift_W=float((A@result.x).max()),
         success=bool(result.success),message=result.message,rows=rows))
    assert result.success,result.message
    spline = BSpline(knots,C@result.x,3,extrapolate=False)
    assert min(spline(grid)-needed)>-1.e-9
    assert all(abs(spline(t,j))<1e-12 for t in (0.,9.) for j in (1,2))
    assert spline(9.)==0.
    print('elevation',hmax,'peak',spline(grid).max(),'initial',spline(0.),flush=True)
    def corrected(t):
        mesh,P,M = engage(t)
        if t>=9.:
            return mesh,P,M
        assert np.max(abs(M-np.eye(4)))<1e-12
        R = P.copy()
        R[:3,3] += n*W*spline(t)
        return mesh,R,M
    return corrected,spline


def retime(cam,baseline,curve,spline,out):
    """Match the original right-edge crossing; a raised tip must enter on time."""
    width = cam['target'].shape[1]
    def crossing(path):
        return brentq(lambda t:min_x(cam,path,t)-width,0.,9.)
    old,raised = crossing(baseline),crossing(curve)
    delay = (raised-old)/(1.-smooth(old/9.))
    assert 0.<=delay<9./1.875
    def clock(t):
        return t+delay*(1.-smooth(t/9.)) if t<9. else t
    def path(t):
        return curve(clock(t))
    times = np.unique(np.r_[np.arange(9*96+1)/96.,[t for _,_,t in exposures() if t<9.]])
    ts = np.array([clock(t) for t in times])
    x = np.array([min_x(cam,path,t) for t in times])
    xc = crossing(path)
    save(out/'timing.json',dict(original_t12=old,raised_t12=raised,corrected_t12=xc,
         lead_t12=float(delay),times_t12=times.tolist(),spline_t12=ts.tolist(),
         min_projected_x=x.tolist(),offset_W=spline(ts).tolist()))
    assert abs(xc-old)<1e-10 and np.min(np.diff(ts))>0.
    assert np.min(x[times<old])>=width and np.max(x[times>old])<width
    assert x[0]>width and x[-1]<width
    print('crossing t12',old,raised,xc,'lead',delay,flush=True)
    return path,times


def check_entry(cam,s,field,corrected,out,times):
    rows = field.sweep(corrected,times,out/'entry_verified.json')
    for bank in rows:
        assert all(r['plate_W']>0. and (r['gap_W'] is None or r['gap_W']>MARGIN) for r in rows[bank])
    for filename,yielded in [('penetration.json',False),('penetration_yield.json',True)]:
        old = read(out/filename)
        verified = []
        for t in old['frame12']:
            _,P,M = corrected(t)
            if not yielded:
                M = np.eye(4)
            F = cam['food']
            V = apply(np.linalg.solve(P,M),F['vertices_source'])/cam['W']
            verified.append(s['axial_depth'](V,F['faces'],s['fork_tips']))
        v = np.array(verified)
        assert v.shape==(97,4) and np.min(np.diff(v,axis=0))>=-1.e-6
        assert (v[-1]>=.015).sum()>=2 and v[np.array(old['frame12'])<=9].max()==0
        assert np.array_equal(v,old['depth_W'])
    # Independently verify no earlier axial penetration on the changed segment.
    tested = []
    for t in times[::4]:
        _,P,M = corrected(t)
        F = cam['food']
        V = apply(np.linalg.solve(P,M),F['vertices_source'])/cam['W']
        tested.append(dict(t12=float(t),depth_W=s['axial_depth'](V,F['faces'],s['fork_tips'])))
    save(out/'precontact.json',dict(original_depth_series_verified=True,rows=tested))
    assert max(max(r['depth_W']) for r in tested)==0.


def planned(src,out,*,outside=False):
    keys,x,s,cam,engage,field = changed_grasp(src,out,outside=outside)
    base = pierce(dict(field.cam,mesh=cam['mesh']))
    curve,spline = elevation(cam,field,engage,out)
    corrected,times = retime(cam,base,curve,spline,out)
    check_entry(cam,s,field,corrected,out,times)
    distance = cv2.resize(x['distance'],(640,480))*5/3
    motion,lift = withdraw(cam,corrected,distance)
    return keys,x,s,cam,motion,lift,field


def probe(src,out):
    keys,x,s,cam,motion,lift,field = planned(src,out)
    save(out/'withdraw.json',lift)
    poses,binding = validate([motion(i/2.) for i in range(65)],cam)
    bad = audit_camera(cam,motion,out/'camera.json')
    assert not bad
    fine = []
    for i,dt,t in sorted(exposures(),key=lambda row:row[2]):
        if t>2.:
            break
        fine.append(dict(t12=t,samples={str(ss):image_sample(cam,motion(t),ss) for ss in (1,2,4,8)}))
    save(out/'edge.json',dict(rows=fine))
    assert all(row['visible']==row['projected'] for f in fine for row in f['samples'].values())


if __name__=='__main__':
    assert len(sys.argv)==3 and all(arg.isalnum() for arg in sys.argv[1:])
    probe(SRC/sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'))
