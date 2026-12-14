"""Evaluate exact native constraints and contact evidence over candidate routes."""
from pinch_floor import np,OUT,read,save,sha,prepare,argparse,perf_counter,project
from pinch_floor_endpoints import source,recover,arcs,interface
from pinch_floor_paths import turn_clock,poses,minimum_margin,ConvexHull,axes,check_exit
from pinch_floor_metrics import metric
from force_motion import support,along_path
from pinch_approach_geometry import _obstacles


def replay(d,data,trial):
    e = trial['terminal']
    R,X = np.array(e['R']),np.array(e['X'])
    path,detail = next(arcs(d.cam,data,X,R,e['record']))
    assert detail==trial['details']
    rate = trial['rate']
    return path if rate==0. else turn_clock(d,data,X,R,path,rate)


def continuous(d,data,path,samples):
    """Re-enforce reach, food, tool, right edge and neighbour tests after any change of timing."""
    P0,M0,X0,A,B,head,g,mesh = data
    times = np.linspace(15.,32.,samples)
    P = np.stack([path(t)[1] for t in times])
    R = P[:,:3,:3]
    X = P[:,:3,3]/d.W+R@A
    hands = X+R@g
    trajectory = hands-hands[0]
    if np.linalg.norm(trajectory,axis=1).max()>=.53:
        return dict(rejected='hand_reach')
    working = np.vstack([B[ConvexHull(B).vertices],head])
    world = working@R.transpose(0,2,1)+X[:,None]
    if minimum_margin(project(world,d.K),640,480).min()<17.:
        return dict(rejected='work_frustum')
    floor = float(((world-d.cam['origin']/d.W)@d.n).min())
    if floor<-1.e-7:
        return dict(rejected='lift_floor',floor_W=floor)
    v = mesh['vertices']/d.W-A
    depth = float(((R[:,2,:]@v.T).min(1)+X[:,2]).min())
    if depth<=.05:
        return dict(rejected='handle_depth',depth_W=depth)
    rods = axes(mesh,d.W)
    endpoints = rods.reshape(4,3)@R.transpose(0,2,1)+P[:,None,:3,3]/d.W
    columns = ((endpoints-d.cam['origin']/d.W)@d.cam['axes']).reshape(-1,2,2,3)
    air = _obstacles(d.Q,columns)
    if air.min()<=0.:
        return dict(rejected='neighbour',gap_W=float(air.min()),time12=float(times[air.min(1).argmin()]))
    return dict(air_gap_W=air.min(0).tolist(),depth_W=depth,floor_W=floor,
                hand_reach_W=float(np.linalg.norm(trajectory,axis=1).max()))


def full(d,data,path):
    edge = check_exit(d,path)
    if edge<=0.:
        return dict(rejected='right_edge',exit_margin_px=edge)
    result = continuous(d,data,path,545)
    if 'rejected' in result:
        return result
    result.update(exit_margin_px=edge,minimum_exit_gap_px=along_path(d.cam,path))
    states = poses(path)[0]
    vis = interface(d.cam,states)
    if vis['minimum']<=0.:
        return dict(result,rejected='hidden',length=vis['length'])
    stats = metric(d,states)
    if stats['all']['min_photo_area']<.60 or stats['all']['min_silhouette_width']<.85 or stats['all']['min_silhouette_aspect']<.75:
        return dict(result,rejected='photo_shape',measure=stats)
    cert = support(d,path)[0]
    if cert['infeasible'] or cert['radius_W']<=0.:
        return dict(result,rejected='force',measure=stats,certificate=cert)
    return dict(result,measure=stats,certificate=cert)


def scan(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    assert a.routes.isidentifier()
    src = OUT/a.routes/folder.name
    config = read(src/'settings.json')
    assert config['inputs']==keys
    rows = source(d,keys,config['parameters']['source'],folder)
    routes = read(src/'proposals.json')
    assert routes
    saved,selected,blocked = {},[],[]
    for idx,trial in enumerate(routes[:a.count]):
        key = trial['id']
        if key not in saved:
            row, = [r for r in rows if r['id']==key]
            saved[key] = recover(d,row)
        geometry,held,data,patches,G,c,evidence = saved[key]
        assert evidence['minimum']>0.
        path = replay(d,data,trial)
        result = continuous(d,data,path,35)
        if 'rejected' not in result:
            result = full(d,data,path)
        item = dict(index=idx,id=trial['id'],endpoint=trial['endpoint_id'],rate=trial['rate'])
        if 'rejected' in result:
            item['rejected'] = result['rejected']
            blocked.append(item)
            print('blocked',item, str(result)[:145])
        else:
            m = result['measure']
            cert = result['certificate']
            item.update(peak=cert['peak_required_normal_mg'],radius=cert['radius_W'],all=m['all'],early=m['initial'])
            print('accepted',item,'elapsed',perf_counter()-d.start)
            selected.append(item)
        save(folder/f'candidate_{idx}.json',dict(trial=trial,result=result))
        if len(selected)>=a.quota:
            break
    save(folder/'summary.json',dict(selected=selected,blocked=blocked,source_sha256=sha(src/'proposals.json')))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('routes')
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--quota',type=int,default=3)
    scan(p.parse_args())
