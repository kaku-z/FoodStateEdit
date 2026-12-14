"""Column-to-surface bounds for diagnosing non-height-field observations."""
from entry_analyze import (OUT,SRC,np,sys,cv2,prepare,save,read,transfer,camera_model,Obstacles,
                           spring,withdraw,audit_camera,exposures,validate,apply,project,njit)
from entry_probe import changed_grasp


@njit(cache=True)
def depth_limits(qx,Q,v,f):
    lower,upper = np.full(len(qx),np.inf),np.full(len(qx),-np.inf)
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
            if min(u,w,1-u-w)<-1.e-9:
                continue
            z = a[2]+u*(b[2]-a[2])+w*(c[2]-a[2])-v0[2]
            lower[t],upper[t] = min(lower[t],z),max(upper[t],z)
    return lower,upper


def bounds(field,M):
    x,q = field.clouds['depth']
    F = field.cam['food']
    v = (apply(M,F['vertices_source'])-field.O)@field.U/field.W
    return depth_limits(x,q,v,F['faces'])


def info(field,M):
    l,h = bounds(field,M)
    hit = np.isfinite(l)
    signed = np.maximum(l,-h)
    assert np.array_equal(np.isfinite(h),hit)
    i = np.argmin(signed)
    g = field.clouds['depth'][1][i]
    xy = project(g@field.U.T*field.W+field.O,field.cam['K']).tolist()
    return dict(points=int(hit.sum()),above=int((h[hit]<=0).sum()),inside=int((signed[hit]<0).sum()),
                gap=float(signed[i]) if hit.any() else None,xy=xy if hit.any() else None)


def probe(src,out):
    keys,x,s,cam,engage,field = changed_grasp(src,out)
    distance = cv2.resize(x['distance'],(640,480))*5/3
    motion,lift = withdraw(cam,engage,distance)
    save(out/'withdraw.json',lift)
    print('joint lift',lift,flush=True)
    poses,binding = validate([motion(i/2.) for i in range(65)],cam)
    rows = []
    for i,M in enumerate(poses['material_poses_camera']):
        if i==0 or i>=18:
            row = dict(frame=i,**info(field,M))
            rows.append(row)
            print(row,flush=True)
    save(out/'observed_points.json',rows)
    for key,M in zip(('initial','after'),(poses['material_poses_camera'][0],poses['material_poses_camera'][-1]),strict=True):
        lo,hi = bounds(field,M)
        select = np.isfinite(lo)
        pts = field.clouds['depth'][1][select]
        np.savez_compressed(out/(key+'_columns.npz'),q=pts,lo=lo[select],hi=hi[select])


if __name__=='__main__':
    assert len(sys.argv)==3 and all(arg.isalnum() for arg in sys.argv[1:])
    probe(SRC/sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'))
