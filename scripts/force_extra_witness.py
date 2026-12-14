"""Identify the limiting component of the best *observed* static grasp without changing contact physics."""
from force_extra import run, prepare, DEST, read, save, sha, np, argparse, BUDGET, H, MU, force_grip
from force_motion import reconstruct
from force_balance import cone_for_grasp, pressure_clear, _beta
from com_margin import box_margin
from foodstateedit.utensils.swept_pinch import axes
from foodstateedit.utensils.equilibrium_pinch import interface


def witness(d,row):
    candidate,grasp = reconstruct(d,row)
    tool,pose,M = grasp
    C,patches,G = cone_for_grasp(d,grasp)
    b = np.r_[pose[:3,:3].T@d.n,np.zeros(3)]
    cert = box_margin(G,b,BUDGET)
    assert abs(cert['beta']-row['beta'])<1.e-7
    force = _beta(np.vstack([G[:3],np.zeros_like(G[3:])]),b)
    assert force>=cert['beta']-1.e-7
    x,y = [p.mean(0) for p,n in patches]
    axis = (y-x)/np.linalg.norm(y-x)
    u = np.r_[np.cross(axis,C-x),axis]
    demand = float(u@b)
    extreme = u@G
    low,high = min(0.,float(extreme.min())),max(0.,float(extreme.max()))
    slack = min(demand-BUDGET*low,BUDGET*high-demand)
    projected = high if demand>=0. else -low
    torsion_mg = abs(demand)/projected if projected>0 else None
    if cert['beta']>0.:
        assert torsion_mg is not None and torsion_mg<=1./cert['beta']+1.e-7
    if cert['radius_W'] is None:
        normal = np.array(cert['dual']['normal'])
        cap = float(max(0.,(normal@G).max()))
        assert abs(normal@b-1.)<1.e-7 and abs(cap-cert['beta'])<1.e-7
    _,P,_,pair,stats = candidate
    touch = d.test(P,np.stack([a for m,a in pair]))
    pressed = d.test(pose,axes(tool,d.W))
    swept = float(pressure_clear(d,candidate,row['pressure_angle']))
    info=dict(id=row['id'],q=row['q'],gap_W=row['gap_W'],pressure_angle=row['pressure_angle'],
              contact_samples=[len(p) for p,n in patches],force_only_mg=(1./force if force>0 else None),
              touch_clearance_W=touch.tolist(),pressure_clearance_W=pressed.tolist(),
              closing_clearance_W=swept,positive_visibility=interface(d.cam,[grasp])['minimum']>0,
              axis_alignment=stats['normal_alignment'],center_tool_W=C.tolist(),
              mean_contacts_tool_W=[x.tolist(),y.tolist()],moment_demand_mgW=demand,
              moment_interval_mgW=[BUDGET*low,BUDGET*high],moment_slack_mgW=slack,
              axial_lower_bound_mg=torsion_mg,static=cert,pressure_det=float(np.linalg.det(M[:3,:3])))
    assert abs(info['pressure_det']-1.)<1.e-8 and min(*touch,*pressed)>=.001
    return info


def readings(src,name,tag,prev):
    folder,keys,_,d,_ = prepare(src,tag)
    parent=DEST/prev/folder.name
    meta=read(parent/'search.json')
    assert meta['inputs']==keys and meta['source']==force_grip.provenance()
    assert (meta['budget_mg'],meta['h_W'],meta['mu'])==(BUDGET,H,MU)
    assert sha(parent/'ranked.json')==meta['archive_sha256']
    rows=read(parent/'ranked.json')
    assert len(rows)==meta['ranked']>0
    top=max(rows,key=lambda x:x['beta'])
    proof=witness(d,top)
    assert np.isfinite(proof['moment_slack_mgW'])
    report=dict(inputs=keys,search=prev,archive_sha256=meta['archive_sha256'],recorded=len(rows),
                static_pass=sum('radius_W' in r for r in rows),nonzero=sum(r['beta']>0 for r in rows),
                best_observed_beta=proof,interpretation='Static at pressure, prior to approach and actual withdrawal.')
    save(folder/'witness.json',report)
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=['s07','s08'])
    parser.add_argument('tag')
    parser.add_argument('--previous',required=True)
    a=parser.parse_args()
    run(a.scene,'witness',a.tag,a.previous,action=readings)

