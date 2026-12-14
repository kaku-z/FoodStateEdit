"""External demand from the saved poses versus the contact wrench cone.
The inverse capacity is a modelled minimum normal force / object weight.
"""
from prepare_seated_pickup import OUT,KEYS,load,save,np,apply,project,native_scene,camera_model,sys
from foodstateedit.utensils.support_wrench import shafts,bowl,force_cone,contact_demand,capacity
from foodstateedit.utensils.pressure_contact import neighbour_points,axes
from foodstateedit.utensils.balanced_pinch import clearance


def neighbours(c,s,tr):
    W=c['W']
    local=neighbour_points(c,s)
    p=c['origin']+W*local@c['axes'].T
    values=[]
    for pose,V in zip(tr['poses_camera'],tr['tool_vertices'],strict=True):
        rods=axes(dict(vertices=V),W)
        points=apply(np.linalg.inv(pose),p)/W
        gap=clearance(points,rods)
        values.append([*gap.min(1),*(gap<0.).sum(1)])
    a=np.array(values)
    frames=np.flatnonzero(a[:,:2].min(1)<0.)
    return dict(samples=len(p),worst_gap_W=a[:,:2].min(0).tolist(),overlap_frames=frames.tolist(),
                peak_overlap_points=a[:,2:].max(0).tolist(),trace=a.tolist())


def probe(c,tr,density,tolerance,friction,plate_m):
    tool=dict(vertices=tr['tool_vertices'][30],faces=tr['tool_faces'])
    C,B,Q=contact_demand(c,tool,tr['poses_camera'][30:],tr['material_poses_camera'][30:],plate_m,thin=density)
    if c['kind']=='chopsticks':
        patches=shafts(Q,tool,c['W'],tolerance)
    else:
        assert c['kind']=='spoon'
        patches=bowl(Q,tool,c['W'],tolerance)
    G=force_cone(patches,C,friction)
    beta=np.array([capacity(G,b) for b in B])
    assert len(beta)==35 and np.all(beta>=0.)
    return dict(surface_samples=len(Q),contact_samples=[len(p) for p,n in patches],tolerance_W=tolerance,
                mu=friction,assumed_plate_m=plate_m,mesh_sampling=density,first_frame=30,
                min_beta=beta.min().item(),median_beta=float(np.median(beta)),minimum_at=int(beta.argmin())+30,
                infeasible=(np.flatnonzero(beta==0)+30).tolist(),capacity=beta.tolist())


def check(arms):
    out=OUT/('support_'+'_'.join(arms))
    out.mkdir()
    for k in KEYS[1:]:
        s,d,donor,src,seed,mask,info=native_scene(k)
        c=camera_model(s,d,load(OUT/'photo24/conditions'/k/'trajectory.npz'),src,donor)
        assert c['kind']==k.split('_')[0]
        for arm in arms:
            tr=load(OUT/arm/'conditions'/k/'motion65.npz')
            summary=dict(case=k,arm=arm,results=[])
            if c['kind']=='chopsticks':
                match=neighbours(c,s,tr)
                summary['visible_neighbours']=match
                print(k,arm,'adjacent',match['worst_gap_W'],match['overlap_frames'],flush=True)
                settings=[(13,.0005,.4,.25),(13,.001,.4,.25),(17,.0005,.4,.25),
                          (17,.001,.4,.25),(17,.001,.3,.30),(17,.001,.5,.20)]
            else:
                settings=[(13,.0005,.4,.25),(13,.001,.4,.25)]
            for args in settings:
                record=probe(c,tr,*args)
                summary['results'].append(record)
                print(k,arm,*args,record['contact_samples'],'min',round(record['min_beta'],6),
                      'frame',record['minimum_at'],'infeasible',len(record['infeasible']),flush=True)
            save(out/(arm+'_'+k+'.json'),summary)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)>1
    check(sys.argv[1:])
