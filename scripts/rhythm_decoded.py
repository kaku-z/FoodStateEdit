"""Freeze the old-arm observer, then compare newly decoded raw LTX videos at both fixed clocks."""
from rhythm_decoded_media import (ROOT,T,OUT,DEST,LOCK,CLOCKS,read,save,utc,sha,Path,cv2,np,sys,
                                  roster,manifest,target,decode,pane)
from rhythm_decoded_flow import observe,values,PARAMS
import traceback
from collections import Counter

RULES=dict(flow=PARAMS,application='Only the 8 previously used LTX development requests, planned seed 11.',
           primary='First LK scale. Both scales must be measurable. No reuse of a guide location, pose or mask.',
           spread='Two scales and spatial leave-one-quadrant-out variants. Flag >2 frame range in timing or >.05 in q5.',
           timing='Onset/half bracket in frame offsets, divide by 24 for seconds. Use upper frame for differences.',
           contents='First decode raw, separately observe planned RGB, then read geometric reference only for bias.',
           pairs='Beat minus old on jointly measurable rows, unweighted. Also restrict to common first-frame IDs.',
           caveat='Timing conditional on continuous tracks. Motion at f28/f30 does not identify a physical contact.')


def codebook():
    code=['rhythm_decoded_media.py','rhythm_decoded_flow.py','rhythm_decoded.py']
    return dict(rules=RULES,files={k:sha(ROOT/'scripts'/k) for k in code},
                numpy=np.__version__,opencv=cv2.__version__,python=sys.version,roster=roster(),
                plan_sha256=sha(T/'beat2/plan.json'))


def assess(obs):
    a,b=obs['windows']
    assert a['win']<b['win']
    rejected=sorted(set(a.get('rejected',[])+b.get('rejected',[])))
    if rejected:
        return dict(status='unresolved',reasons=rejected)
    flags=[]
    if a['spread_flag'] or b['spread_flag']:
        flags.append('high_displacement_scatter')
    clocks={}
    for j in map(str,CLOCKS):
        v=a['clocks'][j]
        variants=[]
        for d in (a,b):
            c=d['clocks'][j]
            if len(c['omit_quadrant'])<3:
                flags.append('limited_spatial_support')
            variants.extend([c]+c['omit_quadrant'])
        if any(x['onset'] is None or 'half' not in x for x in variants):
            return dict(status='unresolved',reasons=['missing_threshold_in_sensitivity'])
        var=np.array([[q['onset'][1],q['half'][1],q['fraction'][1]] for q in variants])
        dr=np.ptp(var,axis=0)
        if dr[0]>2 or dr[1]>2 or dr[2]>.05:
            flags.append('sensitive_to_region_or_window')
        clocks[j]=dict(onset=v['onset'],half=v['half'],fraction=v['fraction'],
                       displacement_R=v['displacement_R'],variants=len(variants),
                       variant_min=var.min(0).tolist(),variant_max=var.max(0).tolist())
    return dict(status='observed',flags=sorted(set(flags)),clocks=clocks)


def measure(folder,row,source,stream):
    # Raw and guide calls have independent optical flow. Only the first-frame region is shared.
    mask,radius=target(row)
    video=decode(source,stream)
    result,archive=observe(video,mask,radius)
    chosen=assess(result)
    q=result['windows'][0]
    support=q['cohort'] if 'cohort' in q else []
    image=pane(video,mask,radius,row['key'],archive['tracks_0'][:,support])
    prefix=folder/(row['key']+'_'+stream)
    np.savez_compressed(prefix.with_suffix('.npz'),**archive)
    save(prefix.with_suffix('.json'),dict(source=source,tracks_sha256=sha(prefix.with_suffix('.npz')),
                                         raw_observation=result,measurement=chosen))
    return chosen,image


def reference(row,src,arm):
    # The input trace is only opened after saving the two sets of decoded measurements.
    path=T/'beat2'/row['key']/'orientation.json'
    ctl=read(path)
    prefix='prior' if arm=='old' else 'new'
    digest=sha(T/src['folder']/'motion.npz')
    assert ctl['old_sha256' if arm=='old' else 'new_sha256']==digest
    clocks={}
    for j in CLOCKS:
        x=ctl[f'fixed{j}_{prefix}']
        d=np.array(x['motion_R'][:15])
        assert d.shape==(15,) and np.isfinite(d).all() and d[-1]>.25
        assert np.max(abs(d[[2,5,10,14]]/d[-1]-x['fraction']))<1.e-9
        h=np.array([x['onset'],x['half']])*24
        assert np.max(abs(h-np.rint(h)))<1.e-9
        onset,half=np.rint(h).astype(int).tolist()
        clocks[str(j)]=dict(onset=onset,half=half,displacement_R=d.tolist(),fraction=x['fraction'])
    return dict(status='reference',clocks=clocks,motion_sha256=digest,orientation_sha256=sha(path))


def vector(entry,key):
    s=entry['clocks'][key]
    return np.array([s['onset'][1],s['half'][1],s['fraction'][1],s['displacement_R'][14]],float)


def summary(pairs):
    out={}
    for j in map(str,CLOCKS):
        rows=[dict(key=k,x=vector(a,j),y=vector(b,j)) for k,a,b in pairs]
        if not rows:
            out[j]=dict(n=0,keys=[])
            continue
        x,y=(np.stack([r[k] for r in rows]) for k in ('x','y'))
        e=x-y
        out[j]=dict(n=len(rows),keys=[r['key'] for r in rows],median_first=np.median(x,0).tolist(),
                    median_second=np.median(y,0).tolist(),median_delta=np.median(e,0).tolist(),
                    mean_delta=e.mean(0).tolist(),mae=np.abs(e).mean(0).tolist(),
                    max_abs=np.abs(e).max(0).tolist(),negative=(e<0).sum(0).tolist(),
                    positive=(e>0).sum(0).tolist(),per_case_delta={r['key']:v.tolist() for r,v in zip(rows,e)})
    return out


def common(folder,old,key,radius):
    # Sensitivity only. Intersect the *initial* grid IDs without tracking between movies.
    tracks=[]
    for p in (folder,old):
        src=p/(key+'_raw.json')
        record=read(src)
        assert sha(src.with_suffix('.npz'))==record['tracks_sha256']
        obs=record['raw_observation']
        assert radius==obs['radius_px']
        ids=obs['windows'][0]['cohort']
        with np.load(src.with_suffix('.npz'),allow_pickle=False) as data:
            m=data['similarity']
            loc=data['tracks_0']@m[:,:,:2].transpose(0,2,1)+m[:,None,:,2]
            tracks.append((data['seeds'],loc,ids))
    assert np.array_equal(tracks[0][0],tracks[1][0])
    idx=sorted(set(tracks[0][2]).intersection(tracks[1][2]))
    seeds=tracks[0][0]
    if len(idx)<max(8,.2*len(seeds)):
        return dict(status='unresolved',reason='few_common_ids',n=len(idx))
    area=cv2.contourArea(cv2.convexHull(seeds[idx]))/(np.pi*radius**2)
    if area<.13:
        return dict(status='unresolved',reason='narrow_common_hull',n=len(idx))
    stats=[]
    for _,loc,_ in tracks:
        result={}
        for j in CLOCKS:
            v=np.median(loc[j:j+15,idx]-loc[j,idx],axis=1)/radius
            w=values(v)
            if 'half' not in w or w['onset'] is None:
                return dict(status='unresolved',reason='missing_common_threshold',n=len(idx))
            result[str(j)]=w
        stats.append(dict(clocks=result))
    return dict(status='observed',n=len(idx),ids=idx,beat=stats[0],old=stats[1])


def bias(rows):
    out={}
    for a,b in [('raw','geometry'),('layout','geometry'),('raw','layout')]:
        valid=[r for r in rows if all(r[m]['status']!='unresolved' for m in [a,b])]
        for flag in [False,True]:
            keep=[r for r in valid if not flag or not (r[a].get('flags') or r[b].get('flags'))]
            out[a+'_minus_'+b+('_strict' if flag else '')]=summary([(r['key'],r[a],r[b]) for r in keep])
    return out


def match(cases,folder,base):
    before=read(base/'summary.json')['cases']
    assert [k['key'] for k in before]==[k['key'] for k in cases]
    pairs=[]; strict=[]; shared=[]; joint=[]
    for a,b in zip(cases,before,strict=True):
        for q in ('first','prompt'):
            assert a['source'][q]==b['source'][q]
        assert a['source']['layout_sha256']!=b['source']['layout_sha256']
        key=a['key']
        if a['raw']['status']!='observed' or b['raw']['status']!='observed':
            continue
        pair=(key,a['raw'],b['raw'])
        pairs.append(pair)
        if not a['raw']['flags'] and not b['raw']['flags']:
            strict.append(pair)
        support=common(folder,base,key,a['radius_px'])
        shared.append(dict(key=key,**support))
        if support['status']=='observed':
            joint.append((key,support['beat'],support['old']))
    save(folder/'common_seeds.json',shared)
    return dict(raw_beat_minus_old=summary(pairs),strict=summary(strict),common_initial_seeds=summary(joint),
                omitted=[r['key'] for r in cases if r['key'] not in [p[0] for p in pairs]])


def inventory(folder):
    return {f.name:sha(f) for f in sorted(folder.iterdir()) if f.is_file()}


def path_for(name):
    assert name.isidentifier()
    return DEST/('decoded_'+name)


def freeze(name):
    folder=path_for(name)
    assert not LOCK.exists()
    s=read(folder/'summary.json')
    assert s['arm']=='old' and s['protocol']==codebook() and len(s['cases'])==8
    for row,case in zip(roster(),s['cases'],strict=True):
        assert case['source']==manifest(row,'old')
        assert case['geometry']==reference(row,case['source'],'old')
    save(LOCK,dict(utc=utc(),old=folder.name,old_inventory=inventory(folder),protocol=s['protocol']))
    print('frozen',LOCK,sha(LOCK),flush=True)


def run(arm,name):
    assert arm in ('old','beat')
    protocol=codebook()
    if arm=='beat':
        lock=read(LOCK)
        assert lock['protocol']==protocol
        base=DEST/lock['old']
        assert base.parent==DEST and inventory(base)==lock['old_inventory']
    else:
        assert not LOCK.exists(),'Old arm and protocol already frozen.'
    folder=path_for(name)
    folder.mkdir(parents=True)
    save(folder/'start.json',dict(utc=utc(),arm=arm,protocol=protocol,lock_sha256=sha(LOCK) if arm=='beat' else None))
    try:
        sheets=dict(raw=[],layout=[])
        rows=[]
        for row in protocol['roster']:
            src=manifest(row,arm)
            result=dict(key=row['key'],source=src,radius_px=target(row)[1])
            for k in ('raw','layout'):
                result[k],panel=measure(folder,row,src,k)
                sheets[k].append(panel)
            result['geometry']=reference(row,src,arm)
            rows.append(result)
            print(row['key'],result['raw']['status'],result['raw'].get('flags'),
                  result['raw'].get('reasons'),result['layout']['status'],flush=True)
        for k,v in sheets.items():
            assert cv2.imwrite(str(folder/(k+'.jpg')),np.vstack(v),[cv2.IMWRITE_JPEG_QUALITY,95])
        fields=['first_onset_threshold_frame','first_half_window_threshold_frame','D5_over_D14','D14_R']
        report=dict(arm=arm,utc=utc(),protocol=protocol,columns=fields,cases=rows,bias=bias(rows))
        if arm=='beat':
            report.update(old=base.name,paired=match(rows,folder,base))
        assert protocol==codebook()
        save(folder/'summary.json',report)
        save(folder/'done.json',dict(utc=utc(),summary_sha256=sha(folder/'summary.json')))
        print('finished',folder/'summary.json',flush=True)
    except Exception:
        save(folder/'failure.json',dict(utc=utc(),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[1] in ('old','freeze','beat')
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    else:
        run(*sys.argv[1:])

