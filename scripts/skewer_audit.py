"""Post-selection geometry checks on paired native controls. No decoder or model files."""
import argparse
from skewer_core import (np, T, Path, HELD, jobs, sha, read, save, load, scene, hits, project,
                         apply, neighbour_trace)
from skewer_solve import check_group, verify_files
from skewer_verify import assembly, steel_inside, gap_summary, CONTACT, EARLY
from skewer_view import signatures


def ingress(g,C,h):
    before,_ = assembly(g,C,h)
    V = g.tool['vertices']
    # The registered point samples are inverted through the original affine
    # deformation to test whether a forged vertex is inside the food volume.
    rows = []
    ts = np.unique(np.r_[EARLY,CONTACT])
    for t in ts:
        _,P,M = before(t)
        active = steel_inside(g,apply(np.linalg.solve(M,P),V))
        count = active[:4*14*16].reshape(4,14,16).sum((1,2))
        rows.append([*count,active[4*14*16:].sum()])
    counts = np.array(rows)
    q = counts[:,:4].sum(1)>0
    assert q.any()
    return dict(steel_onset12=ts[q][0],axis_onset12=g.onset,
                early_vertex_max=int(counts[ts<=9.].sum(1).max()),
                non_tine_peak=int(counts[:,4].max()),
                vertices_at_bind=counts[-1],times12=ts,inside_count=counts)


def pixels(g,C,depth,t,labels):
    xy = project(apply(g.M[t]@C,g.tines.reshape(-1,3)),g.K)
    f = hits(apply(g.M[t],g.V),g.F,g.K,xy)[0]
    steel,tri = hits(apply(g.M[t]@C,g.tool['vertices']),g.tool['faces'],g.K,xy)
    u,v = xy.astype(int).T
    z = g.cam['bg_depth'][v,u]+.001*g.W
    food = ((f<=z)&(f<=steel)).reshape(4,-1)
    owner = np.full(len(xy),-1,dtype=int)
    good = (steel<=z)&(steel<f)
    owner[good] = g.tool['faces'][tri[good],0]//(14*16)
    matched = owner.reshape(4,-1)==np.arange(4)[:,None]
    label = labels[t,v,u].reshape(4,-1)
    rows = []
    for idx,points in enumerate(xy.reshape(4,-1,2)):
        # Keep the original tip/food and steel-run lengths. Here the emergent
        # face must also belong to that very tine in the actual forged mesh.
        j=int(np.argmax(~food[idx]))
        k=j
        while k<len(points) and matched[idx,k]:
            k+=1
        hidden=float(np.linalg.norm(points[j-1]-points[0])) if j>0 else 0.
        clear=float(np.linalg.norm(points[k-1]-points[j])) if k>j else 0.
        active=bool(depth[idx]>=.015 and hidden>=1. and clear>=2.)
        pixel=bool(active and (label[idx,:j]==1).any() and (label[idx,j:k]==2).any())
        rows.append(dict(tine=idx,hidden_px=hidden,matched_steel_px=clear,depth_W=depth[idx],
                         same_mesh_branch=active,label_evidence=pixel))
    return dict(frame=t,branches=sum(r['same_mesh_branch'] for r in rows),
                supported=sum(r['label_evidence'] for r in rows),rows=rows)


def audit(g,folder,solution,changed):
    if changed:
        r = solution['selected']
        C = np.asarray(r['choice']['contact'])
        depth = np.asarray(r['choice']['depths'])
        h = r['route']['approach_height_W']
        motion = folder/'motion.npz'
    else:
        C,depth,h = g.C,g.depth,0.
        motion = Path(g.job['carry'])/'motion.npz'
    data = read(folder/'complete.json')
    assert sha(motion)==data['pose_sha256'] and data['control_sha256']==sha(folder/'control.npz')
    labels = load(folder/'control.npz')['labels']
    m = load(motion)
    assert all(np.array_equal(g.m[k],v) for k,v in m.items() if k!='poses_camera')
    assert np.array_equal(C,m['poses_camera'][28])
    onset = ingress(g,C,h)
    frames = [pixels(g,C,depth,t,labels) for t in HELD]
    vals = np.array([[x['branches'],x['supported']] for x in frames])
    assert vals.shape==(37,2) and np.all(vals[:,0]>=vals[:,1])
    status = dict(held_min=vals.min(0),at_bind=vals[0],late_min=vals[-10:].min(0),
                  late_mean=vals[-10:].mean(0))
    summary = {name:onset[name] for name in ('steel_onset12','early_vertex_max','non_tine_peak')}
    print(g.key,'skewer' if changed else 'coupled1',summary,status,flush=True)
    return dict(cues=status,ingress=onset,frames=frames,columns65=gap_summary(neighbour_trace(g,m['poses_camera'])),
                motion_sha256=data['pose_sha256'],control_sha256=data['control_sha256'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('group')
    ap.add_argument('out')
    args = ap.parse_args()
    root,dest = check_group(args.group),check_group(args.out)
    summary = read(root/'summary.json')
    config = read(root/'inputs.json')
    assert sha(root/'inputs.json')==summary['protocol_sha256']
    verify_files(config)
    study = check_group(config['checks'])
    assert sha(study/'solutions.json')==config['checks_sha256']
    verify_files(read(study/'protocol.json'))
    dest.mkdir()
    protocol = dict(cases=jobs(),frames=HELD,files={Path(__file__).name:sha(Path(__file__))},
                    group=root.name,summary_sha256=sha(root/'summary.json'),labels=['same_tine','with_pixel'])
    save(dest/'protocol.json',protocol)
    reports={}
    for job in jobs():
        key=job['key']
        entry=summary['results'][key]
        sol=study/key/'solution.json'
        assert sha(sol)==entry['solution_sha256']
        s=read(sol)
        g=scene(job,dest/key)
        signatures(g)
        record=dict(coupled1=audit(g,g.folder,s,False),status=entry['status'])
        if entry['status']=='accepted':
            assert sha(root/key/'complete.json')==entry['complete_sha256']
            record['skewer']=audit(g,root/key,s,True)
        else:
            assert entry['status']=='no_feasible_improvement' and not (root/key).exists()
        save(dest/key/'audit.json',record)
        reports[key]=sha(dest/key/'audit.json')
    verify_files(protocol)
    save(dest/'summary.json',dict(audits=reports,protocol_sha256=sha(dest/'protocol.json')))


if __name__=='__main__':
    main()
