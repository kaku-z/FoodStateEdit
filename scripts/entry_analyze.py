"""Fork entry audit. Recompute the original solver, depth test and exposure samples."""
from pathlib import Path
import sys, os
from hashlib import sha256
import json

if not __debug__:
    raise RuntimeError('Enable assertions')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode = True
T = ROOT / 'outputs/pickup_transfer_20261213'
OUT = T / 'entry_repair'
SRC = T / 'dev_extra/inputs'
for name in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
cache = str(OUT/'cache')
os.environ['NUMBA_CACHE_DIR'] = '\\\\?\\'+cache if os.name=='nt' else cache
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np
import cv2
from numba import njit
from run_joint_pickup import prepare, emit, transfer, camera_model, spring, withdraw, chromatic_scale
from run_pickup_scene import validate
from prepare_projected_pickup import read, save, sha, load
from foodstateedit.utensils.natural_motion import apply, project
from foodstateedit.utensils.vertical_clearance import vertex_face
from foodstateedit.utensils.pressure_contact import neighbour_points
from foodstateedit.video.contour_render import raster_depth_normal
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
DT = .12*np.sqrt(.6)


def recompute(name, folder):
    """Generate original engagement and lift from scene inputs, then compare to failure record."""
    src = SRC/name
    keys,x,s,target = prepare(src,'fork',folder)
    distance = cv2.resize(x['distance'],(640,480))*5/3
    tr,fit = transfer(**s,check_stroke=True,placements=None)
    save(folder/'initial.json',fit)
    cam = camera_model(s,dict(target=target),tr,x['photo'],x['support'])
    engage,stats = spring(cam,s,folder)
    save(folder/'engage.json',stats)
    motion,lift = withdraw(cam,engage,distance)
    save(folder/'withdraw.json',lift)
    poses,binding = validate([motion(i/2.) for i in range(65)],cam)
    old = T/'dev_extra/grid'/(name+'_fork')
    for p in ('request.json','initial.json','engage.json','withdraw.json','penetration.json','penetration_yield.json'):
        assert read(folder/p)==read(old/p)
    ref = load(old/'motion.npz')
    assert set(ref)==set(poses) and all(np.array_equal(poses[k],ref[k]) for k in ref)
    assert np.array_equal(cam['target'],x['target'])
    save(folder/'matched.json',dict(old_motion_sha=sha(old/'motion.npz'),original_poses_verified=True,
                                   binding=binding,scene=keys))
    return keys,x,s,cam,engage,motion,lift


def exposures():
    for i in range(1,65):
        for dt in ((0.,-DT,DT) if i<63 else (0.,)):
            yield i, dt, i/2.+dt


def image_sample(cam,state,ss=2):
    """The same geometry, ROI and depth comparisons as native_pickup.layer. No shading."""
    mesh,P,M = state
    F,W,K = cam['food'],cam['W'],cam['K']
    vf,vu = apply(M,F['vertices_source']),apply(P,mesh['vertices'])
    assert np.min(vu[:,2])>0. and np.min(vf[:,2])>0.
    u = project(vu,K)
    screen = np.vstack([project(vf,K),u])
    x0,y0 = np.maximum(0,np.floor(screen.min(0)-4).astype(int))
    x1,y1 = np.minimum([640,480],np.ceil(screen.max(0)+4).astype(int))
    w,h = x1-x0,y1-y0
    assert w>0 and h>0
    Kh = np.array([[ss,0,-x0*ss],[0,ss,-y0*ss],[0,0,1.]])@K
    a,b = int(w*ss),int(h*ss)
    bg = cv2.resize(cam['bg_depth'][y0:y1,x0:x1],(a,b),interpolation=cv2.INTER_NEAREST)
    vis = F['observed_faces']
    zf = np.minimum(*[raster_depth_normal(vf,F['faces'][sel],Kh,a,b)[0] for sel in (vis,~vis)])
    zt = raster_depth_normal(vu,mesh['faces'],Kh,a,b)[0]
    r = np.isfinite(zt)
    food = (zf<=bg+.001*W)&(zf<=zt)
    utensil = (zt<=bg+.001*W)&(zt<zf)
    assert food.sum()>50 and not np.any(food&utensil)
    out = dict(min_x_px=float(u[:,0].min()),projected=int(r.sum()),visible=int(utensil.sum()),
               blocked_by_scene=int((r&(zt>bg+.001*W)).sum()),blocked_by_target=int((r&(zt>=zf)).sum()),
               would_assert=bool(not utensil.any() and u[:,0].min()<639.5))
    if r.any():
        yy,xx = np.nonzero(r)
        gap = (bg[r]-zt[r])/W
        assert np.isfinite(gap).all()
        j = gap.argmax()
        out.update(gap_range_W=[float(gap.min()),float(gap.max())],best_xy=[float(x0+(xx[j]+.5)/ss),float(y0+(yy[j]+.5)/ss)],
                   best_scene_z=float(bg[r][j]),best_tool_z=float(zt[r][j]),visible_fraction=float(utensil.sum()/r.sum()),
                   pixel_box=[float(x0+xx.min()/ss),float(y0+yy.min()/ss),float(x0+(xx.max()+1)/ss),float(y0+(yy.max()+1)/ss)])
    return out


def audit_camera(cam,path,dest):
    rows = []
    for i,dt,t in exposures():
        row = dict(frame=i,substep12=dt,t12=t,**image_sample(cam,path(t)))
        rows.append(row)
        if row['would_assert']:
            print('fails',row,flush=True)
    # f1 through f62 use three samples each. f63 and f64 use only the centre.
    assert len(rows)==62*3+2
    bad = [r for r in rows if r['would_assert']]
    save(dest,dict(samples=len(rows),failed=bad,rows=rows))
    print('camera',len(rows),'failed',len(bad),flush=True)
    return bad


@njit(cache=True)
def minimum_gap(qx,Q,v,f):
    best,index,face = np.inf,-1,-1
    for k in range(len(f)):
        i,j,l = f[k]
        a,b,c = v[i],v[j],v[l]
        left,right = min(a[0],b[0],c[0]),max(a[0],b[0],c[0])
        top,bottom = min(a[1],b[1],c[1]),max(a[1],b[1],c[1])
        r,s = b[0]-a[0], b[1]-a[1]
        p,q = c[0]-a[0], c[1]-a[1]
        det = r*q-p*s
        if abs(det)<1e-16:
            continue
        for t in range(np.searchsorted(qx,left), np.searchsorted(qx,right,side='right')):
            v0 = Q[t]
            if v0[1]<top or v0[1]>bottom:
                continue
            dx,dy = v0[0]-a[0], v0[1]-a[1]
            u,w = (dx*q-dy*p)/det, (dy*r-dx*s)/det
            if min(u,w,1-u-w)<-1e-9:
                continue
            z = a[2]+u*(b[2]-a[2])+w*(c[2]-a[2])-v0[2]
            if z<best:
                best,index,face = z,t,k
    return best,index,face


class Obstacles:
    """Check original colour-filtered samples as well as the extended depth field."""
    def __init__(self,cam,s):
        self.cam = cam
        self.W,self.U,self.O = cam['W'],cam['axes'],cam['origin']
        initial = neighbour_points(cam,s)
        # Include all observed foreground on the geometry grid. No colour threshold
        # or distance-to-target filter for the second diagnostic.
        state = s['state']
        depth = state['after_depth']
        y,x = np.mgrid[:288,:384]
        rays = np.stack([x+.5,y+.5,np.ones_like(x)],axis=-1) @ np.linalg.inv(state['intrinsics']).T
        Q = (rays*depth[:,:,None]-self.O) @ self.U / self.W
        observed = Q[Q[:,:,2]>.004]
        assert np.isfinite(observed).all()
        self.clouds = {}
        for key,points in [('nominal',initial),('depth',observed)]:
            pts = points[np.argsort(points[:,0])]
            self.clouds[key] = (pts[:,0].copy(),pts)
        print('columns',[(key,len(x)) for key,(x,v) in self.clouds.items()],flush=True)

    def test(self,mesh,P,bank,verify=False):
        x,q = self.clouds[bank]
        world = apply(P,mesh['vertices'])
        v = (world-self.O)@self.U/self.W
        gap,idx,j = minimum_gap(x,q,v,mesh['faces'])
        assert np.isfinite(gap) or np.isposinf(gap)
        if verify:
            use = ((q[:,:2]>=v[:,:2].min(0))&(q[:,:2]<=v[:,:2].max(0))).all(1)
            other = -vertex_face(q[use],v,mesh['faces'],1.)[0]
            assert other==gap or abs(other-gap)<1e-10
        xy = None if idx<0 else project(q[idx]@self.U.T*self.W+self.O,self.cam['K']).tolist()
        return dict(gap_W=float(gap) if idx>=0 else None,column=idx,face=j,xy=xy,
                    plate_W=float(v[:,2].min()))

    def sweep(self,path,times,dest,with_food=False):
        summary,results = {},{}
        for bank in self.clouds:
            for tool in (['steel','food'] if with_food else ['steel']):
                def measure(t,check):
                    mesh,P,M = path(t)
                    if tool=='food':
                        mesh = dict(vertices=self.cam['food']['vertices_source'],faces=self.cam['food']['faces'])
                        P = M
                    return dict(t12=float(t),**self.test(mesh,P,bank,check))
                rows = [measure(t,False) for t in times]
                relevant = [r for r in rows if r['gap_W'] is not None]
                if relevant:
                    low = min(relevant,key=lambda r:r['gap_W'])
                    assert measure(low['t12'],True)==low
                else:
                    low = None
                summary[bank+'_'+tool] = dict(minimum=low,overlapping=sum(r['gap_W']<0 for r in relevant))
                results[bank+'_'+tool] = rows
        save(dest,dict(summary=summary,rows=results))
        print(dest.name,summary,flush=True)
        return results


def diagnose(name,dest):
    _,_,s,cam,engage,path,lift = recompute(name,dest)
    bad = audit_camera(cam,path,dest/'camera.json')
    assert bad
    first = bad[0]
    sample = path(first['t12'])
    finer = {str(ss):image_sample(cam,sample,ss) for ss in (1,2,4,8)}
    save(dest/'first.json',dict(first=first,scale=finer))
    print('first supersampled',finer,flush=True)
    field = Obstacles(cam,s)
    critical = np.unique(np.r_[np.arange(65)/2.,[r['t12'] for r in bad]])
    field.sweep(path,critical,dest/'clearance.json',with_food=True)


if __name__=='__main__':
    assert len(sys.argv)==3 and all(s.isalnum() for s in sys.argv[1:])
    diagnose(sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'))
