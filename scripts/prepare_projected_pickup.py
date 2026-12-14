"""Generate motion-only controls on the three previously inspected development photos."""
import json, sys
from pathlib import Path
from shutil import copyfile
from hashlib import sha256
import numpy as np
import cv2
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from measure_right_contact_events import axial_depth, fork_tips
from foodstateedit.utensils.natural_motion import apply, plan_natural_motion, project
from foodstateedit.utensils import projected_pickup as pp
from probe_icip_plate_support import polygon

DEV=ROOT/'outputs/icip_identity_development_20261208'
HIST=ROOT/'outputs/icip_heldout_first_bite_20261207_screened'
GEO=ROOT/'outputs/icip_complete_entity_20261209_r2'
OUT=ROOT/'outputs/pickup_contact_20261213'
KEYS=['fork_1562172600','chopsticks_1561405332','spoon_1560444892']

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def save(path,values):
    with path.open('x',encoding='utf8') as f:
        json.dump(values,f,ensure_ascii=False,indent=2,allow_nan=False)

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)

def picture(path):
    return np.asarray(Image.open(path).convert('RGB'))

def scene(key):
    kind=key.split('_')[0]
    spec=next(c for c in read(HIST/'frozen/protocol.json')['cases'] if c['id']==key)
    first=HIST/'frozen'/key/'first.png'
    assert sha(first)==spec['first_sha256']
    rgb=picture(first)
    assets=DEV/'cause_diagnostics/assets'/key
    W=read(assets/'geometry.json')['placement']['plate_width']
    state,model,tool,prior=[load(assets/(x+'.npz')) for x in ('source_state','payload','utensil_carry','trajectory')]
    K=state['intrinsics']
    assert K.shape==(3,3) and np.isfinite(state['original_depth']).all()
    mesh=dict(tool,vertices=apply(np.linalg.inv(prior['poses_camera'][-1]),tool['vertices']))
    tips=fork_tips(tool,prior,W) if kind=='fork' else np.empty((0,3))
    if kind=='spoon':
        path=DEV/'conditions'/key
        old,_=plan_natural_motion(kind,model,tool,prior,state,W,settle_grasp=True)
        old={k:v[::3] for k,v in old.items()}
        cut=picture(assets/'cavity_mask.png')[...,0]>127
        target=polygon(cut.shape,spec['piece_polygon'])
        base=rgb.copy()
        base[cut]=picture(assets/'conserved_proxy.png')[cut]
    else:
        assert kind in ('fork','chopsticks')
        path=GEO/'conditions'/key
        old=load(path/'trajectory_fixed.npz')
        model=load(path/'entity.npz')
        base=picture(path/'source_after.png')
        target=picture(path/'target.png')[...,0]>127
        cut=picture(path/'removed.png')[...,0]>127
        assert np.array_equal(cut,target)
        y,x=np.mgrid[:288,:384]
        rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(K).T
        o,n=state['T_plate'][:3,3],state['T_plate'][:3,2]
        state['after_depth']=np.where(cut,(o@n)/(rays@n),state['original_depth'])
    assert (state['after_depth']>0).all() and np.isfinite(state['after_depth']).all()
    assert sha(path/'layout.npy')==read(path/'condition.json')['layout_sha256']
    assert old['poses_camera'].shape==(33,4,4) and old['load_attached'].argmax()==15
    plate=polygon(target.shape,spec['support_polygon'])
    # A colour-distance field from observed plate samples guides endpoint visibility.
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2Lab).astype(float)
    med=np.median(lab[plate],axis=0)
    d=np.linalg.norm((lab-med)*[.48,1.,1.],axis=-1)
    others=(d>max(17,np.percentile(d[plate],98)+5))&~(cv2.dilate(target.astype('uint8'),np.ones((7,7),np.uint8))>0)
    others=cv2.morphologyEx(others.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    dist=cv2.distanceTransform(1-others,cv2.DIST_L2,5)
    return dict(kind=kind,model=model,mesh=mesh,state=state,W=W,distance_to_other=dist,fork_tips=tips,
                axial_depth=axial_depth), dict(rgb=rgb,base=base,old=old,cut=cut,target=target,path=path,first=first)


def frame_mesh(s, tr, i):
    if s['kind']=='chopsticks':
        return pp.chopsticks_mesh(tr['opening'][i]/s['W']+2*pp.ChopsticksSpec().tip_radius,scale=s['W'])
    return s['mesh']


def evidence(s,tr):
    """Evaluate pose at each frame independently of material binding."""
    V=s['model']['vertices_source']
    faces=s['model']['faces']
    K=s['state']['intrinsics']
    W=s['W']
    n=s['state']['T_plate'][:3,2]
    o=s['state']['T_plate'][:3,3]
    P,M=tr['poses_camera'],tr['material_poses_camera']
    positions=V.mean(0)@M[:,:3,:3].transpose(0,2,1)+M[:,:3,3]
    uv=project(positions,K)
    lift=(positions-positions[15])@n/W
    axis=pp.unit(uv[-1]-uv[15])
    progress=(uv[15:]-uv[15])@axis
    tip=project(P[:,:3,3],K)
    rows=[]
    for i in range(33):
        v=apply(np.linalg.solve(P[i],M[i]),V)/W
        vertices=apply(P[i],frame_mesh(s,tr,i)['vertices'])
        floor=float(np.min((vertices-o)@n)/W)
        row=dict(frame=i,clearance_W=floor,height_W=float(lift[i]),uv=uv[i].tolist(),tip=tip[i].tolist())
        if s['kind']=='fork':
            depths=axial_depth(v,faces,s['fork_tips'])
            row.update(inside_W=depths,engaged=int(np.sum(np.array(depths)>=.015)))
            ready=row['engaged']>=2
        elif s['kind']=='chopsticks':
            hit=pp.section_hits(v,faces,0.,0.)
            if hit is None:
                row.update(section=False)
                ready=False
            else:
                bounds,normals=hit
                gap=bounds-np.array([-.5,.5])*tr['opening'][i]/W
                row.update(section=True,tip_offsets_W=gap.tolist(),alignment=normals.tolist())
                ready=bool(abs(gap).max()<=.004)
        else:
            assert s['kind']=='spoon'
            b=v[np.unique(faces[s['model']['bottom_faces']])]
            spec=pp.SpoonSpec()
            r=(b[:,0]/spec.bowl_a)**2+(b[:,1]/spec.bowl_b)**2
            inside=r<1
            row.update(coverage=float(inside.mean()))
            if inside.any():
                gap=float(np.min(b[inside,2]-spec.bowl_c*(1-np.sqrt(1-r[inside]))))
                row.update(bowl_gap_W=gap)
                ready=bool(row['coverage']>=.80 and abs(gap)<=.004)
            else:
                ready=False
        rows.append(dict(row,ready=ready))
    rel=np.linalg.solve(P[15:],M[15:])
    return dict(frames=rows,bind=rows[15],first_ready=[x['frame'] for x in rows[:16] if x['ready']][:1],
                reverse_px=float(np.maximum(-np.diff(progress),0).sum()),
                lift_backslide_W=float(np.maximum(-np.diff(lift[15:]),0).sum()),
                peak_entry_px=float(np.linalg.norm(np.diff(tip[:15],axis=0),axis=1).max()),
                min_clearance_W=min(r['clearance_W'] for r in rows),
                binding_error=float(np.max(abs(rel-rel[0]))))


def render(s,d,tr):
    from foodstateedit.utensils.real_scene import utensil_rgb
    from foodstateedit.conservation.rigid_state import render_payload
    from foodstateedit.video.contour_render import raster_depth_normal
    W=s['W']
    K=s['state']['intrinsics']
    bg=s['state']['after_depth']
    food=s['model']
    frames=[];labels=[];depths=[]
    for i in range(33):
        pose=tr['poses_camera'][i]
        transform=tr['material_poses_camera'][i]
        mesh=frame_mesh(s,tr,i)
        material_rgb,_,_=render_payload(dict(food,transform=transform),d['rgb'],K,384,288)
        tool_rgb,_=utensil_rgb(mesh,pose,s['kind'],d['rgb'],K,384,288)
        tz,_=raster_depth_normal(apply(pose,mesh['vertices']),mesh['faces'],K,384,288)
        fz,_=raster_depth_normal(apply(transform,food['vertices_source']),food['faces'],K,384,288)
        food_mask=np.isfinite(fz)&(fz<=tz)&(fz<=bg+.001*W)
        tool_mask=np.isfinite(tz)&~food_mask&(tz<=bg+.001*W)
        frame=d['base'].copy()
        frame[food_mask]=material_rgb[food_mask]
        frame[tool_mask]=tool_rgb[tool_mask]
        if i==0:
            assert not tool_mask.any(), 'utensil must start out of frame'
            frame=d['rgb'].copy()
        frames.append(frame)
        labels.append(food_mask.astype(np.uint8)+2*tool_mask.astype(np.uint8))
        depths.append(np.where(food_mask,fz,np.where(tool_mask,tz,bg)).astype('float32'))
    return np.stack(frames),np.stack(labels),np.stack(depths)


def setup(dest):
    dest.mkdir()
    (dest/'frozen').mkdir()
    for name in ('protocol.json','protocol.sha256'):
        copyfile(HIST/'frozen'/name,dest/'frozen'/name)
    assert sha(dest/'frozen/protocol.json')==(dest/'frozen/protocol.sha256').read_text().strip()
    for k in KEYS:
        (dest/'frozen'/k).mkdir()
        copyfile(HIST/'frozen'/k/'first.png',dest/'frozen'/k/'first.png')
        (dest/'conditions'/k).mkdir(parents=True)


def store(dest,key,d,tr,frames,labels,depths,report):
    path=dest/'conditions'/key
    ref=np.load(d['path']/'layout.npy',allow_pickle=False)
    assert frames.dtype==np.uint8 and frames.shape==ref.shape==(33,288,384,3)
    assert np.array_equal(frames[0],d['rgb']) and np.isfinite(depths).all()
    assert labels.shape==depths.shape==(33,288,384)
    assert (labels[15:]==1).any((1,2)).all() and (labels[15:]==2).any((1,2)).all()
    keep=labels==1
    delta=float(np.abs(frames.astype('float32')-ref).mean())
    assert delta>0
    np.save(path/'layout.npy',frames)
    np.savez_compressed(path/'layers.npz',labels=labels,z=depths,target=d['target'],cut=d['cut'])
    np.savez_compressed(path/'trajectory.npz',**tr)
    info=dict(case=key,status='ready',source_sha256=sha(d['first']),layout_sha256=sha(path/'layout.npy'),
              previous_layout_sha256=sha(d['path']/'layout.npy'),trajectory_sha256=sha(path/'trajectory.npz'),
              delta_l1=delta,visible_load_px=keep.sum((1,2)).tolist(),**report)
    save(path/'condition.json',info)
    print('control',key,'delta_l1',delta,'visible pixels',info['visible_load_px'][15::4],flush=True)
    ids=[3,7,10,12,14,16,19,22,26,31]
    sheet=np.vstack([np.hstack(frames[ids[i:i+2]]) for i in range(0,len(ids),2)])
    Image.fromarray(sheet).save(path/'preview.png')


def run(dest):
    setup(dest)
    for key in KEYS:
        s,d=scene(key)
        tr,report=pp.plan(**s)
        before,after=evidence(s,d['old']),evidence(s,tr)
        print(key,report,before['bind'],after['bind'],flush=True)
        assert after['binding_error']<1e-9 and after['min_clearance_W']>0
        assert after['reverse_px']<1e-7 and after['lift_backslide_W']<1e-7
        assert all(t['ready'] for t in after['frames'][14:])
        assert after['peak_entry_px']<before['peak_entry_px']
        save(dest/'conditions'/key/'motion.json',dict(before=before,after=after))
        frames,labels,depths=render(s,d,tr)
        store(dest,key,d,tr,frames,labels,depths,dict(motion=report))
    save(dest/'run_info.json',dict(cases=KEYS,seeds=[11,23],changed='tool approach, acquisition, coupled 3D and projected transport',
        shared='geometry, background, material, VACE mask, text, size, sampling',
        controls={'fork':'entity','chopsticks':'entity','spoon':'legacy'}))


if __name__=='__main__':
    assert __debug__
    run(OUT/sys.argv[1])
