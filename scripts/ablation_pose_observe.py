"""Derive exposure, fixed-photo J, and two separate onset readings for rendered pose cells."""
from ablation_pose_setup import (sys,ROOT,T,DEST,PARENT,ARMS,KEYS,utc,settings,read,save,
                                 sha,short,hashes,check_files,protocol)
import argparse
import csv
import os
from pathlib import Path

CACHE=settings(0)
import ablation_pose_cache as obs
from ablation_pose_cache import np,cv2,cc,st,vc,FRAMES,SHIFTS,OBS,EDGES,material,frame_terms,as_pair
from hashlib import sha256
from retime_lift import progress
from rhythm_decoded import observe,assess,target,LOCK,RULES
from threadpoolctl import threadpool_info
import numba

assert Path(numba.config.CACHE_DIR)==CACHE
os.environ['NUMBA_CACHE_DIR']=str(CACHE)
assert cv2.getNumThreads()==numba.get_num_threads()==1 and not cv2.ocl.useOpenCL()
assert all(x['num_threads']==1 for x in threadpool_info() if x['user_api']=='blas')
H0='37dad5aa6f5c068d717de6e1d83a89c8a9b59e1c626367606a18fd24cfc6cb22'
HR='159a081e5f6bd6d00440041e56b969f3c2e1f4b11e03b87b93a1e3160ca71e84'
HISTORY=T/'carry_contrast/control.json'
FLOW=T/'carry_rhythm/protocol.json'
PUBLIC=['ablation_pose_setup','ablation_pose_cache','surface_trace','visible_flux','visible_contrast','carry_contrast']
OBSERVERS=['ablation_pose_observe','rhythm_decoded_media','rhythm_decoded_flow','rhythm_decoded',
           'carry_rhythm','retime_lift','rhythm_measure']


def specifications():
    assert sha(HISTORY)==H0 and sha(FLOW)==HR
    previous=read(HISTORY)
    assert previous['mode']=='control' and previous['protocol_sha256']==cc.FROZEN
    assert previous['script_sha256']==sha(ROOT/'scripts/carry_contrast.py')
    assert set(previous['cases'])==set(KEYS)=={row['key'] for row in cc.protocol()}
    assert np.array_equal(previous['frames'],FRAMES) and np.array_equal(previous['shifts_px'],SHIFTS)
    observer=read(FLOW)
    assert observer['script']==sha(ROOT/'scripts/carry_rhythm.py') and observer['observer']==sha(LOCK)
    locked=read(LOCK)['protocol']
    assert locked['rules']==RULES and np.__version__==locked['numpy'] and cv2.__version__==locked['opencv']
    assert all(sha(ROOT/'scripts'/name)==value for name,value in locked['files'].items())
    assert set(KEYS)=={r['key'] for r in observer['rows']}
    return previous,observer


def measurement_plan(digest):
    roster=protocol(digest)
    spec=read(DEST/'manifest.json')
    assert spec['protocol_sha256']==digest and spec['complete_blocks']==len(KEYS)
    assert spec['counts']==dict(complete=40,rejected=0,error=0)
    references,observer=specifications()
    registered=dict(utc=utc(),pose_sha256=digest,manifest_sha256=sha(DEST/'manifest.json'),
        scoring_files=hashes([ROOT/'scripts'/(k+'.py') for k in PUBLIC]),
        readout_files=hashes([ROOT/'scripts'/(k+'.py') for k in OBSERVERS]+[HISTORY,FLOW,LOCK]),
        arms=ARMS,cases=KEYS,comparisons=EDGES,frames=FRAMES,shifts=SHIFTS,
        mode='control',colors='RGB uint8 in original 640 by 480 control coordinates',
        support='All four share the locked original point IDs and fixed pair normalization. Pair and four-way intersections are separate.',
        source='a1t1 reads coupled1 control and carry motion only. All other arms read the pose factorial.',
        onset='f28 and f30. Independently measure material projections and the fixed flow observer on the rendered pixels.',
        effects=obs.CONTRASTS)
    OBS.mkdir()
    (OBS/'motion').mkdir()
    save(OBS/'protocol.json',registered)
    return roster,references,observer,registered


def geometry(surface,x,data,motion,arm,carry):
    values={}
    for b in (28,30):
        stats=progress(surface,x['target'],data[0],motion['material_poses_camera'][b:b+35])
        if arm[1]=='1':
            tag='prior' if arm[3]=='0' else 'new'
            frozen=carry['fixed'+str(b)+'_'+tag]
            for k in ('motion_R','fraction','onset','half'):
                assert np.max(abs(np.asarray(stats[k])-frozen[k]))<1.e-8
        frames=np.asarray([stats['onset'],stats['half']])*24
        assert np.max(abs(frames-np.rint(frames)))<1.e-9
        onset,half=np.rint(frames).astype(np.int64).tolist()
        values[str(b)]=dict(onset=onset,half=half,displacement_R=stats['motion_R'],fraction=stats['fraction'])
    return dict(status='observed',flags=[],clocks=values)


def rgb_onset(key,arm,clip,mask,radius):
    # Original carry_rhythm observation in BGR, with the native 640 arm's linear colour rescaling.
    movie=np.empty((65,576,768,3),np.uint8)
    for i,im in enumerate(clip):
        movie[i]=cv2.resize(im[...,::-1],(768,576),interpolation=cv2.INTER_LINEAR)
    raw,tracks=observe(movie,mask,radius)
    result=assess(raw)
    assert result['status'] in ('observed','unresolved')
    dest=OBS/'motion'/key
    with (dest/(arm+'.npz')).open('xb') as stream:
        np.savez_compressed(stream,**tracks)
    save(dest/(arm+'.json'),dict(case=key,arm=arm,input_rgb_sha256=obs.digest(clip),
        scaled_bgr_sha256=obs.digest(movie),raw=raw,measurement=result,track_sha256=sha(dest/(arm+'.npz'))))
    return result


def build(row,ref,rhythm):
    key=row['key']
    src=Path(row['job']['src'])
    carry=Path(row['job']['carry'])
    assert src==T/rhythm['src'] and sha(src/'scene.npz')==rhythm['scene']
    keys,data=st.scene(src)
    assert keys==row['request']
    x=st.load(src/'scene.npz')
    photo=x['photo']
    surface=st.load(src/'surface.npz')
    carry_record=read(carry/'orientation.json')
    mask,radius=target(rhythm)
    fixed,den=vc.denominator(photo,data)
    assert (vc.response(photo,st.project(data[-2],data[0]),fixed)[0]==1).all()
    den.update(core_points=len(data[-2]),source_points_sha256=obs.digest(data[-2]),photo_sha256=obs.digest(photo))
    assert den==ref['denominator']
    (OBS/'motion'/key).mkdir()
    tracks,clips,times,sources=[],{},{},{}
    for arm in ARMS:
        if arm=='a1t1':
            rgb_folder,motion_folder=PARENT/key,carry
        else:
            rgb_folder=motion_folder=DEST/arm/key
        rec,rgb,labels=cc.control(rgb_folder,keys,row['kind'],photo,28)
        h=rec['pose_sha256']
        expected=read(DEST/arm/key/'complete.json')
        assert rec['control_sha256']==expected['control_sha256'] and h==expected['pose_sha256']
        if arm=='a1t1':
            assert rec['control_sha256']==ref['hashes']['carry'] and h==ref['hashes']['carry_motion']
            assert obs.digest(labels)==ref['hashes']['carry_labels']
        else:
            assert rec['arm']==arm
        sources[arm]=dict(control=short(rgb_folder/'control.npz'),control_sha256=rec['control_sha256'],
            motion=short(motion_folder/'motion.npz'),motion_sha256=h,labels_sha256=obs.digest(labels))
        tracks.append(cc.track(data,motion_folder,h,labels,28))
        clips[arm]=rgb
        timing=geometry(surface,x,data,st.load(motion_folder/'motion.npz'),arm,carry_record)
        optic=rgb_onset(key,arm,rgb,mask,radius)
        times[arm]=dict(geometry=timing,flow=optic,flow_details_sha256=sha(OBS/'motion'/key/(arm+'.json')))
        print(key,arm,'geometry onset',timing['clocks']['28']['onset'],'flow',optic['status'],
              optic['clocks']['28']['onset'] if optic['status']=='observed' else optic['reasons'],flush=True)
    uv,active,guarded=[np.stack(x) for x in zip(*tracks,strict=True)]
    y,u=np.nonzero(data[-3])
    xy=np.c_[u+.5,y+.5]
    assert np.max(abs(xy-st.project(data[-2],data[0])))<1.e-8
    offsets=np.asarray(st.OFFSETS,dtype=np.int64)
    a,b=fixed[:2]
    which=((xy[b]-xy[a])[:,None,:]==offsets[None]).all(2)
    assert (which.sum(1)==1).all()
    arrays=dict(arms=np.array(ARMS),frames=FRAMES,shifts=SHIFTS,uv=uv,active=active,guarded=guarded,
        source_xyz=data[-2],source_weights=data[-1],source_xy=xy,offsets=offsets,
        direction=which.argmax(1).astype(np.int64),**dict(zip(obs.REF_FIELDS,fixed,strict=True)))
    path=OBS/(key+'.npz')
    with path.open('xb') as stream:
        np.savez_compressed(stream,**arrays)
    meta=dict(key=key,denominator=den,sha256=sha(path),sources=sources,arrays={k:obs.digest(v) for k,v in arrays.items()})
    bundle=material(key,meta)
    assert all(np.array_equal(a,v) for a,v in zip(fixed,bundle.ref,strict=True))
    for value in ('uv','active','guarded'):
        assert np.array_equal(getattr(bundle,value),arrays[value])
    return bundle,clips,times,meta

def check_reproduction(result,ref):
    differences=[]
    for a,b in zip(result['frames']+[result['mean'],result['terminal']],
                   ref['frames']+[ref['mean'],ref['terminal']],strict=True):
        if 'frame' in a:
            assert a['frame']==b['frame']
        current=a['cells']['a1t1']
        history=b['carry']
        for k in ('C','J','exact','guarded','count','weak','reversed'):
            differences.append(abs(current[k]-history[k]))
        differences.extend(abs(np.asarray(current['shift_J'])-b['shifts']['carry']).tolist())
    assert np.max(differences)<1.e-10
    return max(differences)


def evaluate(bundle,clips,ref):
    h=sha256()
    rows=[frame_terms(bundle,k,[clips[a][f] for a in ARMS],h) for k,f in enumerate(FRAMES)]
    bundle.metadata['support_sha256']=h.hexdigest()
    result=obs.aggregate_terms(bundle.key,rows,h.hexdigest())
    result['full_reproduction_max_error']=check_reproduction(result,ref)
    result['pair_support_sha256']={}
    worst=0.
    # Check the four-arm vectorization against the untouched two-arm function
    # on every example, every edge, every frame and every shift.
    for name,left,right in EDGES:
        inds=[ARMS.index(left),ARMS.index(right)]
        pair_digest=sha256()
        for k,f in enumerate(FRAMES):
            original=vc.measure(bundle.ref,bundle.uv[inds,k],bundle.active[inds,k],bundle.guarded[inds,k],
                [clips[left][f],clips[right][f]],pair_digest)
            joint=as_pair(rows[k],name,left,right)
            assert set(original)==set(joint)
            for field in original:
                e=float(np.max(np.abs(original[field]-joint[field])))
                assert e<1.e-10,(name,k,field,e)
                worst=max(e,worst)
        result['pair_support_sha256'][name]=pair_digest.hexdigest()
    result['pair_reproduction_max_error']=worst
    bundle.metadata['pair_support_sha256']=result['pair_support_sha256']
    print(bundle.key,'J',[result['mean']['cells'][a]['J'] for a in ARMS],
          'Linf full',result['full_reproduction_max_error'],'pairs',worst,flush=True)
    return dict(mean=vc.mean(rows),terminal=rows[-1]),result


def clock_summary(clocks,method,base,stable=False):
    def values(key):
        out={}
        for a in ARMS:
            row=clocks[key][a][method]
            if row['status']=='observed' and not (stable and row['flags']):
                out[a]=row['clocks'][str(base)]['onset'][1]
        return out
    timing={k:values(k) for k in KEYS}
    all4=[k for k in KEYS if len(timing[k])==4]
    summary=dict(all_four_n=len(all4),all_four_keys=all4,delay_by_case=timing,pairs={})
    if all4:
        a=np.array([[timing[k][arm] for arm in ARMS] for k in all4])
        summary.update(all_four_mean=np.mean(a,axis=0),all_four_median=np.median(a,axis=0),
                       effects_on_means=obs.named_effects(np.mean(a,axis=0)))
    for name,left,right in EDGES:
        keys=[k for k in KEYS if left in timing[k] and right in timing[k]]
        pair=dict(n=len(keys),keys=keys,left=left,right=right)
        if keys:
            delta=np.array([timing[k][right]-timing[k][left] for k in keys])
            pair.update(median=float(np.median(delta)),mean=float(np.mean(delta)),
                        earlier=int((delta<0).sum()),tied=int((delta==0).sum()),later=int((delta>0).sum()))
        summary['pairs'][name]=pair
    return summary


def results(aggregate,groups,control,times):
    levels={}
    for scope in ('mean','terminal'):
        data={k:v[scope] for k,v in aggregate.items()}
        average=vc.mean(list(data.values()))
        by_photo=vc.mean([vc.mean([data[k] for k in block]) for block in groups.values()])
        levels[scope]=dict(action_equal=obs.report_terms(average),photo_equal=obs.report_terms(by_photo))
        current=levels[scope]['action_equal']['cells']['a1t1']
        recorded=read(HISTORY)[scope]['carry']
        assert max(abs(current[k]-recorded[k]) for k in ('C','J','exact','guarded','weak','reversed'))<1.e-10
    clocks={a:{str(b):clock_summary(times,m,b,strict) for b in (28,30)}
            for a,m,strict in [('geometry','geometry',False),('flow','flow',False),('unflagged_flow','flow',True)]}
    entries=[]
    for key in KEYS:
        for arm in ARMS:
            c=control[key]['mean']['cells'][arm]
            tr=times[key][arm]
            flow=tr['flow']
            entry=dict(key=key,arm=arm,**{k:v for k,v in c.items() if k!='shift_J'},
                common4_C=control[key]['mean']['common4_C'],
                terminal_J=control[key]['terminal']['cells'][arm]['J'],flow_status=flow['status'],
                flow_flags_or_reasons='|'.join(flow['flags'] if flow['status']=='observed' else flow['reasons']))
            for b in ('28','30'):
                entry['geometry_onset_'+b]=tr['geometry']['clocks'][b]['onset'][1]
                entry['flow_onset_'+b]=flow['clocks'][b]['onset'][1] if flow['status']=='observed' else None
            entries.append(entry)
    with (OBS/'cells.csv').open('x',encoding='utf8',newline='') as stream:
        table=csv.DictWriter(stream,fieldnames=list(entries[0]))
        table.writeheader()
        table.writerows(entries)
    header=dict(protocol_sha256=sha(OBS/'protocol.json'),arms=ARMS,frames=FRAMES)
    save(OBS/'control.json',dict(**header,groups=groups,cases=control,**levels))
    save(OBS/'timing.json',dict(**header,cases=times,summary=clocks))
    print('action mean J',[(a,levels['mean']['action_equal']['cells'][a]['J']) for a in ARMS])
    print('effects',levels['mean']['action_equal']['effects'])
    print('joint observations',[(k,v['28']['all_four_n']) for k,v in clocks.items()],flush=True)


def run(digest):
    roster,history,flow,registration=measurement_plan(digest)
    cases={}
    controls={}
    times={}
    aggregate={}
    groups={}
    for row in roster['cases']:
        key=row['key']
        old=history['cases'][key]
        rhythm,=[x for x in flow['rows'] if x['key']==key]
        bundle,clips,times[key],cases[key]=build(row,old,rhythm)
        aggregate[key],controls[key]=evaluate(bundle,clips,old)
        groups.setdefault(bundle.denominator['photo_sha256'],[]).append(key)
        del bundle,clips
    assert len(groups)==6 and sum(map(len,groups.values()))==10
    results(aggregate,groups,controls,times)
    check_files(registration['scoring_files'])
    check_files(registration['readout_files'])
    index=dict(arms=ARMS,frames=FRAMES,shifts=SHIFTS,pose_sha256=digest,
        measurement_sha256=sha(OBS/'protocol.json'),control_sha256=sha(OBS/'control.json'),
        timing_sha256=sha(OBS/'timing.json'),csv_sha256=sha(OBS/'cells.csv'),cases=cases,completed_utc=utc())
    save(OBS/'index.json',index)
    print('verified index',sha(OBS/'index.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('digest')
    args=p.parse_args()
    run(args.digest)
