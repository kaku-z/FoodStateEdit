"""Reopen a saved transfer. Quantify whether ignoring torque hides a force-budget failure."""
import argparse
import os
from pathlib import Path
import sys
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    root = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(root))
    for key in ('OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_NUM_THREADS',
                'MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['NUMBA_CACHE_DIR']=str(root/'outputs/pickup_transfer_20261213/force_grip/numba')

from scipy.optimize import linprog
from force_grip import T, read, save, sha, cv2, np
from force_balance import _beta, BUDGET, MU, H
from com_margin import measure, SCALE, _ray
from foodstateedit.utensils.support_wrench import contact_demand, shafts, force_cone


def correction(G,b):
    """Smallest hypothetical line displacement at the specified budget."""
    f = b[:3]
    parallel = np.outer(f,f)/(f@f)
    reduced = np.vstack([G[:3],parallel@G[3:]])
    if BUDGET*_beta(reduced,np.r_[f,parallel@b[3:]])<1.:
        return dict(status='no_offset_can_balance',distance_W=None)
    # Columns of D map delta to [0, delta x f].
    D = np.vstack([np.zeros((3,3)),np.cross(np.eye(3),f).T])
    n = G.shape[1]
    equality = SCALE[:,None]*np.column_stack([G,-D,np.zeros(6)])
    A = np.zeros((7,n+4))
    A[0,:n] = 1.
    A[1:,-4:-1] = np.vstack([np.eye(3),-np.eye(3)])
    A[1:,-1] = -1.
    solution = linprog(np.r_[np.zeros(n+3),1.], A_eq=equality,b_eq=b*SCALE,
                       A_ub=A,b_ub=np.r_[BUDGET,np.zeros(6)],method='highs-ds',
                       bounds=[(0.,None)]*n+[(None,None)]*3+[(0.,None)],
                       options=dict(threads=1,primal_feasibility_tolerance=1.e-9,
                                    dual_feasibility_tolerance=1.e-9))
    assert solution.success,solution.message
    x,delta,t = solution.x[:n],solution.x[n:n+3],solution.x[-1]
    assert x.min()>-1.e-7 and x.sum()<=BUDGET+1.e-7 and abs(np.abs(delta).max()-t)<1.e-7
    assert np.abs(G@x-b-D@delta).max()<1.e-7
    return dict(status='offset_exists',distance_W=float(t),delta_W=delta.tolist())


def common_correction(G,demands):
    """Exact-separation LP for one hypothetical offset shared by all 35 frames."""
    cone = np.c_[G.T*SCALE,-np.ones(G.shape[1])]
    cuts = [np.r_[a,-1.] for a in np.vstack([np.eye(3),-np.eye(3)])]
    rhs = [0.]*6
    delta = np.zeros(3)
    sequence = []
    for _ in range(48):
        beta = []
        for b in demands:
            target = b.copy()
            target[3:] += np.cross(delta,b[:3])
            ratio,y,q,_ = _ray(G,cone,np.zeros(6),target,1.)
            beta.append(ratio)
            if BUDGET*ratio < 1.-2.e-7:
                a = np.cross(b[:3],y[3:])
                bound = BUDGET*q-y@b
                assert a@delta-bound>1.e-7
                cuts.append(np.r_[a,0.])
                rhs.append(bound)
        sequence.append(dict(distance_W=float(np.abs(delta).max()),min_beta=min(beta),
                             separating_planes=len(cuts)-6))
        if BUDGET*min(beta)>=1.-2.e-7:
            return dict(status='offset_exists',delta_W=delta.tolist(),
                        distance_W=float(np.abs(delta).max()),iterations=sequence)
        lp = linprog([0.,0.,0.,1.],A_ub=np.array(cuts),b_ub=rhs,
                     bounds=[(None,None)]*3+[(0.,None)],method='highs-ds',
                     options=dict(threads=1,primal_feasibility_tolerance=1.e-9,
                                  dual_feasibility_tolerance=1.e-9))
        if lp.status==2:
            return dict(status='no_common_offset',distance_W=None,iterations=sequence)
        assert lp.success and np.max(np.array(cuts)@lp.x-rhs)<2.e-7,lp.message
        delta = lp.x[:3]
        assert abs(np.abs(delta).max()-lp.fun)<1.e-7
    raise AssertionError('no converged common-offset certificate')


def explain(src, version, output):
    assert version.isidentifier() and output.isidentifier()
    folder = T/version/(src.name+'_chopsticks')
    meta = read(folder/'result.json')
    keys = read(src/'identity.json')
    assert keys==read(folder/'request.json')['input_sha256']
    for file in ('scene.npz','surface.npz'):
        assert keys[file]==sha(src/file)
    with np.load(src/'scene.npz') as scene, np.load(src/'surface.npz') as surf:
        cam = dict(kind='chopsticks',W=float(scene['W']),axes=scene['plate'][:3,:3],
                   food=dict(vertices_source=surf['vertices_source'],faces=surf['faces']))
        accepted = meta['status']=='accepted'
        if accepted:
            archive = folder/'motion.npz'
            complete = read(folder/'complete.json')
            assert complete['control_sha256']==sha(folder/'control.npz') and complete['request']==keys
            with np.load(folder/'control.npz') as state:
                labels = state['labels']
                assert labels.shape==(65,480,640) and labels.dtype==np.uint8
                assert np.array_equal(state['xor'][0],scene['photo'])
                assert np.array_equal(labels[0]==1,scene['target'])
                assert not labels[-1,scene['target']].any()
                assert all((labels[30:]==j).any((1,2)).all() for j in (1,2))
            assert sha(archive)==read(folder/'com_margin.json')['motion_sha256']
            with np.load(archive) as state:
                assert np.array_equal(state['load_attached'],np.arange(65)>=30)
                P,M = state['poses_camera'][30:],state['material_poses_camera'][30:]
                assert np.abs(state['tool_vertices'][30:]-state['tool_vertices'][30]).max()<1.e-8*cam['W']
                tool = dict(vertices=state['tool_vertices'][30],faces=state['tool_faces'])
        else:
            assert meta['status']=='rejected' and not (folder/'control.npz').exists()
            archive = folder/'rejected_transfer.npz'
            with np.load(archive) as state:
                P,M = state['poses_camera'],state['material_poses_camera']
                tool = dict(vertices=state['tool_vertices'],faces=state['tool_faces'])
    check = measure(cam,tool,P,M,budget=BUDGET,h=H,mu=MU)
    assert check['radius_W']==meta['radius_W'] and check['peak_required_normal_mg']==meta['peak_required_normal_mg']
    assert bool(check['radius_W'] is not None and check['radius_W']>0.)==accepted
    C,demands,Y = contact_demand(cam,tool,P,M,.25,thin=13)
    G = force_cone(shafts(Y,tool,cam['W'],H),C,MU,count=12)
    i = int(np.argmin([k['beta'] for k in check['frames']]))
    b = demands[i]
    full = check['frames'][i]['beta']
    force = _beta(np.vstack([G[:3],np.zeros_like(G[3:])]),np.r_[b[:3],np.zeros(3)])
    assert force>=full-1.e-7
    if accepted:
        assert not check['infeasible']
        local = joint = dict(status='nominal_supported',distance_W=0.)
    else:
        local = correction(G,b)
        joint = common_correction(G,demands)
        if joint['distance_W'] is not None:
            assert local['distance_W'] is not None and joint['distance_W']>=local['distance_W']-1.e-7
    report = dict(plan=folder.relative_to(T).as_posix(),sha256=sha(archive),status=meta['status'],
                  radius_W=check['radius_W'],worst_frame=check['worst_frame'],infeasible=check['infeasible'],
                  peak_force_frame=i+30,required_normal_mg=check['peak_required_normal_mg'],
                  force_only_mg=1./force if force>0 else None,
                  hypothetical_shift_at_peak=local,hypothetical_common_shift=joint)
    dest = T/output/folder.name
    dest.mkdir(parents=True)
    save(dest/'explanation.json',report)
    print(report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('version')
    p.add_argument('output')
    a = p.parse_args()
    cv2.setNumThreads(1)
    explain(a.src,a.version,a.output)

