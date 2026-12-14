"""Prioritise preservation of signed viewing angles within the same native endpoint set."""
from pinch_floor import np,cv2,save,read,sha,argparse,prepare,qmc,project,footprint,apply,perf_counter
from pinch_floor_endpoints import source,recover,terminal,options,visual
from pinch_floor_ray import unit,Rotation,ConvexHull,axes,minimum_margin,_right_margin
from foodstateedit.video.contour_render import raster_depth_normal


def order(d,data,distance,patches,limit):
    P,M,X0,A,B,head,g,mesh = data
    cam,K,W,n = d.cam,d.K,d.W,d.n
    target = cam['target']
    radius = np.sqrt(target.sum()/np.pi)
    initial = P[:3,:3]
    palm = initial@g
    back = unit(palm-n*(n@palm))
    start = project(X0,K)
    u = qmc.Sobol(6,seed=37).random_base2(16)
    a = u[:,0]*2.*np.pi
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
    pull = X+R@g-X0-palm
    out = pull@back
    ok = (np.linalg.norm(pull,axis=1)<.53)&(pull@n>.02)&(out>.015)&(np.linalg.norm(X-X0,axis=1)<.50)
    ok &= np.all((goal>18.)&(goal<[622.,462.]),axis=1)
    tool = mesh['vertices']/W-A
    hull = tool[ConvexHull(tool).vertices]
    face = B[ConvexHull(B).vertices]
    work = np.vstack([face,head])
    ids = np.flatnonzero(ok)
    ids = ids[(R[ids,2,:]@hull.T).min(1)+X[ids,2]>.05]
    handles = axes(mesh,W)-A
    segment = handles.reshape(-1,3)@R[ids].transpose(0,2,1)+X[ids,None]
    ids = ids[_right_margin(K,segment)>0.]
    assert len(ids)
    sdf = cv2.distanceTransform((~target).astype('uint8'),2,5)
    normals = np.array([unit(norm.mean(0)) for pts,norm in patches])
    centres = np.array([pts.mean(0) for pts,norm in patches])-A
    start_dot = (unit(centres+X0@initial)*normals).sum(1)
    pool = []
    for j in range(0,len(ids),384):
        z = ids[j:j+384]
        screen = project(work@R[z].transpose(0,2,1)+X[z,None],K)
        margin = minimum_margin(screen,640,480)
        locs = np.flatnonzero(margin>=18.)
        if len(locs)==0:
            continue
        i = z[locs]
        x,y = screen[locs].astype(int).transpose(2,0,1)
        off = sdf[y,x].min(1)
        behind = (distance[y[:,:len(face)],x[:,:len(face)]]<1.5).mean(1)
        effort = .13*(yaw[i]/30.)**2+.10*(roll[i]/38.)**2+.1*((pitch[i]+10.)/30.)**2
        cost = (1.9*behind+.13*((h[i]-.29)/.046)**2+.12*((length[i]-150)/80.)**2+effort
               +.25*np.maximum(0.,1.-margin[locs]/56.)+.4*np.maximum(0.,1.-off/radius)
               +.22*np.maximum(0.,1.-out[i]/.125)+.18*np.sin(a[i])+.13*(1.-np.cos(a[i])))
        local = np.einsum('ni,nij->nj',X[i],R[i])
        signed = (unit(centres+local[:,None])*normals).sum(2)*np.sign(start_dot)
        turn = np.linalg.norm(unit(X0@initial)-unit(local),axis=1)
        benefit = np.minimum(signed,.42).min(1)+.25*np.minimum(signed,.42).mean(1)
        predicted = cost-2.5*benefit+.80*turn
        pool.extend((float(v),float(e),int(ii),float(m)) for ii,m,e,gap,v in
                    zip(i,margin[locs],cost,off,predicted,strict=True) if gap>3.)
    # Cross-check one native option to police any divergence in proposal generation.
    Xn,Rn,q = next(options(d,data,distance,patches))
    idx = q['endpoint_id']
    assert len(pool)==q['feasible_hull']
    assert np.allclose(X[idx],Xn) and np.allclose(R[idx],Rn)
    assert sum(k==idx for _,_,k,_ in pool)==1
    print('unchanged native workspace',len(pool),'initial dot',start_dot,'elapsed',perf_counter()-d.start)
    accepted = 0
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
        accepted += 1
        if accepted==limit:
            break


def run(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    rows = source(d,keys,a.source,folder)
    ref = visual(d,np.eye(4),None,None)
    ends = []
    for row in rows[:a.count]:
        geom,held,data,patches,G,c,evidence = recover(d,row)
        if evidence['minimum']<=0.:
            continue
        ns = np.stack([unit(n.mean(0)) for p,n in patches])
        scores = []
        for i,(X,R,record) in enumerate(order(d,data,distance,patches,a.limit)):
            state,angle = terminal(d,held,data,X,R)
            gap,area = footprint(d,state,c)
            if gap.min()<=0.:
                continue
            shape = visual(d,state[2],state[0],state[1])[:4]/ref[:4]
            dot = (ns*(unit(apply(state[1],c))@state[1][:3,:3])).sum(1)
            scores.append(dict(id=row['id'],record=record,angle=angle,margin_px=gap.tolist(),
                               area_px2=area[:,:3].tolist(),shape=shape.tolist(),
                               X=X.tolist(),R=R.tolist(),dot=dot.tolist()))
        print('grip',row['id'],'examined',i+1,'positive',len(scores),
              'shape pass',sum(v['shape'][0]>=.60 for v in scores),'elapsed',perf_counter()-d.start)
        save(folder/(row['id']+'.json'),scores)
        ends.extend(scores)
    save(folder/'terminal.json',ends)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('--count',type=int,default=3)
    p.add_argument('--limit',type=int,default=256)
    run(p.parse_args())

