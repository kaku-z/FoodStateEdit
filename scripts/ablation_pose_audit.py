"""Check cross-arm invariants directly in saved arrays, and export the 40-cell ledger."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from ablation_pose_setup import (ROOT,T,DEST,PARENT,ARMS,KEYS,settings,read,save,sha,short,
                                 protocol,check_files,utc)

settings(0)
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import BPoly
from threadpoolctl import threadpool_info

TOL=1.e-8
FIELDS=('poses_camera','material_poses_camera')
PATHS=('control.npz','motion.npz','complete.json')


def archive(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def content(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def frames(folder):
    d=archive(folder/'control.npz')
    assert set(d)=={'xor','labels'}
    v,lab=d['xor'],d['labels']
    assert v.shape==(65,480,640,3) and lab.shape==v.shape[:3] and v.dtype==lab.dtype==np.uint8
    np.bitwise_xor.accumulate(v,axis=0,out=v)
    return v,lab


def center(surface):
    vertices=surface['vertices_source']
    p=vertices.mean(0)
    triangles=(vertices-p)[surface['faces']]
    mass=np.einsum('ij,ij->i',np.cross(triangles[:,0],triangles[:,1]),triangles[:,2])/6.
    assert abs(mass.sum())>1.e-12
    return p+(mass@triangles.sum(1))/(4.*mass.sum())


def verify_time(clock,t,d,eta):
    f=np.arange(28,65)
    assert np.array_equal(clock['frames'],f)
    assert clock['eta']==(eta if t else 0.) and clock['clock_applied']==bool(t)
    assert (clock['start'],clock['finish'])==((28,64) if t else (30,60))
    phase=np.asarray(clock['phase'])
    nodes=np.asarray(clock['nodes'])
    assert nodes.shape==(104,3) and phase.shape==(37,)
    grid=[]
    for i in range(29,65):
        h=i/2.
        grid.append([i,h])
        if i<63:
            grid.extend([[i,h+j*.12*np.sqrt(.6)] for j in (-1,1)])
    assert np.array_equal(nodes[:,:2],grid)
    assert content(phase)==clock['phase_sha256'] and content(nodes)==clock['node_sha256']
    at=np.r_[f,2*nodes[:,1]]
    values=np.r_[phase,nodes[:,2]]
    assert np.min(values)==0 and np.max(values)==1
    if t:
        # Independently check the Bernstein polynomial and the inverse-time
        # identity. All current eta equal one, which reduces to F(u).
        assert eta==1.
        weights=np.r_[0.,np.cumsum(d)/len(d)]
        weights[-1]=1.
        expected=BPoly(weights[:,None],[0.,1.])(np.clip((at-28.)/36.,0.,1.))
        assert np.all(np.diff(phase)>0)
    else:
        expected=np.clip((at-30.)/30.,0.,1.)
    error=float(np.max(abs(values-expected)))
    assert error<1.e-12
    return error


def compare(x,y):
    assert x.shape==y.shape
    per_frame=[]
    count=[]
    for a,b in zip(x,y,strict=True):
        diff=abs(a.astype(np.int16)-b)
        count.append(int((diff!=0).any(-1).sum()))
        per_frame.append(float(diff.mean()))
    u=np.flatnonzero(count)
    result=dict(rgb_l1=np.mean(per_frame),changed_pixels=sum(count),
                first_change=int(u[0]) if len(u) else None,last_change=int(u[-1]) if len(u) else None)
    return result


def input_record(row,arm,digest):
    key=row['key']
    folder=DEST/arm/key
    receipt=DEST/'logs'/arm/(key+'.json')
    rec=read(receipt)
    assert rec['key']==key and rec['arm']==arm and rec['protocol_sha256']==digest
    assert rec['log_sha256']==sha(ROOT/rec['log'])
    data=dict(arm=arm,key=key,tool=row['kind'],a=int(arm[1]),t=int(arm[3]),
        from_dir=short(folder),status=rec['status'],exit_code=rec['exit_code'],
        receipt_sha256=sha(receipt),log_sha256=rec['log_sha256'],seconds=rec['seconds'])
    if rec['status']=='complete':
        assert rec['exit_code']==0
        for name,f in zip(('control_sha256','pose_sha256','complete_sha256'),PATHS,strict=True):
            assert rec[name]==sha(folder/f)
            data[name]=rec[name]
        return data
    if rec['status']=='rejected':
        assert rec['exit_code']==3 and rec['rejected_sha256']==sha(folder/'rejected.json')
        data['failed_checks']=','.join(rec['reasons'])
    else:
        assert rec['status']=='error' and rec['exit_code']!=0
        data['failed_checks']=rec['log']
    return data


def verify_cell(row,digest,entry,photo,target,baseline,prior,m0,c,W,coef):
    arm=entry['arm']
    key=row['key']
    folder=ROOT/entry['from_dir']
    meta=read(folder/'complete.json')
    assert meta['protocol_sha256']==digest and meta['arm']==arm and meta['key']==key
    assert meta['parent']==row['job'] and meta['request']==row['request']
    assert read(folder/'request.json')==dict(kind=row['kind'],input_sha256=row['request'])
    assert meta['binding']['bind_frame']==28 and meta['tool']==row['kind']
    assert meta['control_sha256']==entry['control_sha256'] and meta['pose_sha256']==entry['pose_sha256']
    assert meta['prior_sha256']==prior['prior_sha256'] and meta['coupled1_sha256']==prior['control_sha256']
    assert meta['receiver']==prior['receiver'] and meta['original_pixels']==int(target.sum())
    assert meta['orientation']==sha(folder/'orientation.json')
    for f,h in meta['audit'].items():
        assert sha(folder/f)==h
    clock,angle,geo,dyn,force,stats=[read(folder/(f+'.json')) for f in
        ('clock','orientation','geometry','dynamics','support','render')]
    assert not angle['failures'] and all(geo['checks'].values()) and all(dyn['checks'].values())
    assert 0<=geo['relative_volume_error']==meta['relative_volume_error']<TOL
    assert geo['binding']==meta['binding'] and angle['new_sha256']==entry['pose_sha256']
    assert meta['resources']['numba']==meta['resources']['opencv']==1
    assert all(x['threads']==1 for x in meta['resources']['blas'])
    a,t=entry['a'],entry['t']
    assert (a,t)==(meta['angle_factor'],meta['time_factor'])
    assert meta['rotation_eta']==(row['rotation_eta'] if a else 0.)
    assert meta['time_eta']==clock['eta'] and np.array_equal(angle['theta'],row['theta_rad'] if a else np.zeros(3))
    assert meta['theta_rad']==angle['theta']
    err=verify_time(clock,t,coef,row['time_eta'])
    assert force['wrench_tested']==(row['kind']!='fork')
    if force['wrench_tested']:
        assert [x['frame'] for x in force['frames']]==list(range(28,65))
        assert not force['infeasible'] and 0<force['peak_required_normal_mg']<=5. and force['radius_W']>0
        assert all(x['status']=='feasible' and x['radius_W']>0. for x in force['frames'])
        entry.update(peak_normal_mg=force['peak_required_normal_mg'],radius_W=force['radius_W'],
                     max_lp_residual=max(x['max_lp_residual'] for x in force['frames']))
    rgb,labels=frames(folder)
    m=archive(folder/'motion.npz')
    assert np.array_equal(rgb[0],photo) and np.array_equal(labels[0]==1,target)
    assert np.array_equal(rgb[:29],baseline[0][:29]) and np.array_equal(labels[:29],baseline[1][:29])
    assert not labels[-1,target].any() and stats['suffix_shutter_nodes']==104
    assert meta['exposed']==(target&(labels==0)).sum((1,2)).tolist()
    assert content(rgb)==stats['rgb_sha256'] and content(labels)==stats['labels_sha256']
    assert np.array_equal(m['load_attached'],np.arange(65)>=28)
    for name in ('tool_vertices','tool_faces'):
        assert np.array_equal(m[name],m0[name])
    for name in FIELDS:
        v=m[name]
        assert v.dtype==np.float64 and np.isfinite(v).all() and v.shape==(65,4,4)
        assert np.array_equal(v[:29],m0[name][:29])
    p,h=(m[name][28:] for name in FIELDS)
    link=np.linalg.solve(p,h)
    binding=float(np.max(abs(link-link[0])))
    assert binding<TOL
    x=h[:,:3,:3]@c+h[:,:3,3]
    if not t:
        assert np.max(abs(x[:3]-x[0]))<TOL and np.max(abs(x[-5:]-x[-1]))<TOL
    entry.update(photo_sha256=content(photo),label_sha256=content(labels),rgb_sha256=content(rgb),
        bound_phase_sha256=clock['phase_sha256'],shutter_sha256=clock['node_sha256'],
        receiver_sha256=stats['completed_sha256'],orientation_sha256=meta['orientation'],
        bind_error=binding,relative_volume_error=geo['relative_volume_error'],clock_error=err,
        angle_deg=float(np.rad2deg(np.linalg.norm(angle['theta']))),eta=clock['eta'],
        nominal_min_clearance_W=geo['binding']['min_plate_clearance_W'],
        actual_rms_jerk_ratio=max(dyn['continuous'][3]),full_l1=meta['vs_coupled1_l1'],
        fingerprint_match=(entry['control_sha256']==prior['control_sha256'] and
                           entry['pose_sha256']==prior['pose_sha256']))
    if arm=='a1t1':
        assert np.array_equal(rgb,baseline[0]) and np.array_equal(labels,baseline[1])
        archived=archive(Path(row['job']['carry'])/'motion.npz')
        assert all(np.array_equal(v,archived[k]) for k,v in m.items())
        assert entry['full_l1']==0.
    else:
        assert entry['full_l1']>0.
    return SimpleNamespace(rgb=rgb,lab=labels,motion=m,phase=np.asarray(clock['phase']),clock=clock,
                           center=x/W,stats=stats,folder=folder)

def verify_pair(z0,z1,left,right,theta):
    # Each comparison flips exactly one prescribed factor. A date-stamped
    # receiver solution is common. Per-frame occlusion is allowed to change.
    assert (left[1]!=right[1]) != (left[3]!=right[3])
    for name in ('clean_sha256','completed_sha256','prefix_sha256','label_prefix_sha256'):
        assert z0.stats[name]==z1.stats[name]
    values=compare(z0.rgb,z1.rgb)
    assert values['changed_pixels']>0 and values['rgb_l1']>0. and values['first_change']>=29
    values.update(left=left,right=right,label_changes=int((z0.lab!=z1.lab).sum()))
    separation=float(np.linalg.norm(z0.center-z1.center,axis=1).max())
    values['max_center_delta_W']=separation
    if left[3]==right[3]:
        assert np.array_equal(z0.phase,z1.phase)
        for name in ('phase_sha256','node_sha256','center_sha256','node_center_sha256'):
            assert z0.clock[name]==z1.clock[name]
        assert separation<TOL
        r0=z0.motion['poses_camera'][28:,:3,:3]
        r1=z1.motion['poses_camera'][28:,:3,:3]
        u=z0.phase
        smooth=u**3*(10.-15.*u+6.*u*u)
        adjustment=Rotation.from_rotvec(smooth[:,None]*theta).as_matrix()
        err=float(abs(r0@adjustment-r1).max())
        assert err<TOL
        values['adjustment_matrix_error']=err
        if left[3]=='0':
            assert np.array_equal(z0.rgb[:30],z1.rgb[:30]) and np.array_equal(z0.lab[:31],z1.lab[:31])
    else:
        assert not np.array_equal(z0.phase,z1.phase) and separation>1.e-6
        assert np.array_equal(z0.rgb[-1],z1.rgb[-1]) and np.array_equal(z0.lab[-1],z1.lab[-1])
        assert all(np.array_equal(z0.motion[k][-1],z1.motion[k][-1]) for k in FIELDS)
        assert values['last_change']<64
    return values


def verify_case(row,digest,d):
    key=row['key']
    check_files(row['files'])
    job=row['job']
    x=archive(Path(job['src'])/'scene.npz')
    c=center(archive(Path(job['src'])/'surface.npz'))
    photo,target=x['photo'],x['target']
    W=float(x['W'])
    original=archive(Path(job['base'])/'motion.npz')
    parent=PARENT/key
    baseline=frames(parent)
    prior=read(parent/'complete.json')
    records=[]
    cells={}
    for arm in ARMS:
        entry=input_record(row,arm,digest)
        records.append(entry)
        if entry['status']=='complete':
            cells[arm]=verify_cell(row,digest,entry,photo,target,baseline,prior,original,c,W,d)
    comparisons=[]
    for left,right in (('a0t0','a1t0'),('a0t1','a1t1'),('a0t0','a0t1'),('a1t0','a1t1')):
        if left in cells and right in cells:
            comparisons.append(verify_pair(cells[left],cells[right],left,right,np.array(row['theta_rad'])))
    assert len(comparisons)==4 or len(cells)<4
    print(key,len(cells),'complete.',len(comparisons),'paired checks.',
          'mean L1',[round(z['rgb_l1'],6) for z in comparisons],flush=True)
    return records,dict(key=key,eligible=len(cells)==4,comparisons=comparisons)


def export(spec,digest):
    assert all(x['num_threads']==1 for x in threadpool_info() if x['user_api']=='blas')
    assert sha(DEST/'protocol.json')==digest
    verify=[]
    for name,order in (('pilot',spec['order'][:2]),('rest',spec['order'][2:])):
        group=read(DEST/(name+'.json'))
        assert group['protocol_sha256']==digest
        assert group['receipts']==[sha(DEST/'logs'/a/(k+'.json')) for a,k in order]
        verify.append(group)
    coef=np.array(read(T/'beat3/clock.json')['d'])
    records=[]
    paired=[]
    for row in spec['cases']:
        entries,pairs=verify_case(row,digest,coef)
        records.extend(entries)
        paired.append(pairs)
    assert len(records)==40 and len({(r['key'],r['arm']) for r in records})==40
    stats={name:sum(r['status']==name for r in records) for name in ('complete','rejected','error')}
    assert stats['complete']==sum(group['completed'] for group in verify)
    assert stats['error']==sum(group['errors'] for group in verify)
    assert stats['rejected']==sum(group['rejected'] for group in verify)
    assert len({r['photo_sha256'] for r in records if r['status']=='complete'})<=6
    ordered=sorted(records,key=lambda r:(ARMS.index(r['arm']),KEYS.index(r['key'])))
    save(DEST/'pair_checks.json',dict(protocol_sha256=digest,cases=paired))
    fields=list(dict.fromkeys(k for r in ordered for k in r))
    with (DEST/'manifest.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(ordered)
    script=Path(__file__)
    manifest=dict(schema='pose-factorial-manifest-v1',protocol_sha256=digest,counts=stats,
        complete_blocks=sum(x['eligible'] for x in paired),complete_archive_matches=sum(
            x['status']=='complete' and x['arm']=='a1t1' and x['fingerprint_match'] for x in ordered),
        script_sha256=sha(script),csv_sha256=sha(DEST/'manifest.csv'),
        pair_checks_sha256=sha(DEST/'pair_checks.json'),created_utc=utc(),cells=ordered)
    save(DEST/'manifest.json',manifest)
    lines=[]
    files=[DEST/f for f in ('manifest.json','manifest.csv','protocol.json','pair_checks.json','pilot.json','rest.json')]
    files.extend(ROOT/r['from_dir']/name for r in ordered if r['status']=='complete' for name in PATHS)
    for path in files:
        lines.append(sha(path)+'  '+path.relative_to(DEST).as_posix())
    with (DEST/'SHA256SUMS.txt').open('x',encoding='ascii',newline='\n') as f:
        f.write('\n'.join(lines)+'\n')
    print('counts',stats,'complete blocks',manifest['complete_blocks'],'exact archives',manifest['complete_archive_matches'])
    print('manifest',sha(DEST/'manifest.json'),'ledger',sha(DEST/'SHA256SUMS.txt'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('digest')
    args=p.parse_args()
    export(protocol(args.digest),args.digest)
