"""Read-only phase landmarks for a future motion fit. No trajectory or video is generated."""
from rhythm_measure import (DEST,ROOT,read,output,sha,records,controls,nearest,interval,overview,med,
                            np,sys,traceback,Path)


def binding(rec,window):
    t=rec['ts']-rec['attach']
    a,b=nearest(t,-2/24.),nearest(t,2/24.)
    z=rec['xy'][a:b+1,window['ids']]
    assert np.isfinite(z).all()
    if rec['mode']=='real':
        assert len(window['ids'])>=12 and np.max(rec['noise'][a:b+1])<=.05
    d=np.median(z-z[0],axis=1)
    span=float(np.linalg.norm(d[:,None]-d[None],axis=2).max())
    return dict(key=rec['key'],start_s=float(t[a]),stop_s=float(t[b]),span_R=span,
                before_R=float(np.linalg.norm(d[nearest(t,0.)-a])))


def common_landmarks(rows):
    assert all('rejected' not in r['contact_windows'][-1] for r in rows)
    report=dict(contact=overview(rows,'contact'),attach=overview(rows,'attach'))
    w=[r['attach_windows'][-1] for r in rows]
    p20=[k['fraction'][1] for k in w]
    report['fraction_020_range']=[min(p20),max(p20)]
    report['contact_to_attach_range_s']=[min(r['contact_to_attach_s'] for r in rows),
                                          max(r['contact_to_attach_s'] for r in rows)]
    if rows[0]['mode']=='real':
        report['median_lift_annotation_s']=med([r['attach_to_lift_annotation_s'] for r in rows])
    else:
        report['median_full_half_interval_s']=med([r['control_full_half_s'] for r in rows])
    return report


def estimate(src,folder):
    assert src.isidentifier()
    base=DEST/src
    protocol=read(base/'protocol.json')
    for f,v in protocol['sources'].items():
        assert sha(ROOT/f)==v
    hashes={k:sha(base/k) for k in ('measurements.json','summary.json','protocol.json')}
    rows=read(base/'measurements.json')
    groups={k:[r for r in rows if r['mode']==k and 'fraction' in r['attach_windows'][-1]]
            for k in ('real','prior','ray1')}
    assert [len(g) for g in groups.values()]==[5,11,11]
    raw={}
    for rec in records():
        rec.update(mode='real',attach=float(rec['ts'][rec['events'][2]]))
        raw['real',rec['key']]=rec
    for rec in controls():
        raw[rec['mode'],rec['key']]=rec
    out={}
    for mode,group in groups.items():
        out[mode]=common_landmarks(group)
        patches=[]
        for r in group:
            rec=raw[mode,r['key']]
            assert rec['source']==r['source']
            w=r['attach_windows'][-1]
            patches.append(binding(rec,w))
        out[mode]['handoff']=dict(samples=patches,median_span_R=med([r['span_R'] for r in patches]),
                               below_005R=sum(r['span_R']<=.05 for r in patches))
    p=out['real']; q=out['ray1']
    thresholds=q['fraction_020_range']
    p['above_ray1_020_max']=sum(r['attach_windows'][-1]['fraction'][1]>thresholds[1] for r in groups['real'])
    checks=[]
    for shift in (-1,0,1):
        sample=[]
        for r in groups['real']:
            a=raw['real',r['key']]
            b=int(a['events'][2])+shift
            obs=interval(dict(a,attach=a['ts'][b]),'attach',.6)
            sample.append(dict(key=r['key'],interval=obs))
        good=[x['interval'] for x in sample if 'fraction' in x['interval']]
        checks.append(dict(offset_frames=shift,n=len(good),
                           median_fraction=med([x['fraction'] for x in good]),
                           median_half_s=med([x['passage_s'][1] for x in good]),sample=sample))
    p['attach_mark_sensitivity']=checks
    assert np.allclose(checks[1]['median_fraction'],p['attach']['median_fraction'])
    p['leave_one_out']=[]
    for i,r in enumerate(groups['real']):
        subset=groups['real'][:i]+groups['real'][i+1:]
        s=overview(subset,'attach')
        p['leave_one_out'].append(dict(held_out=r['key'],fraction_020=s['median_fraction'][1],
                                       half_s=s['median_passage_s'][1]))
    landmarks=[]
    for i,frac in enumerate((.25,.5,.75)):
        a=np.array(p['attach']['median_passage_s'][i])
        b=np.array(q['attach']['median_passage_s'][i])
        landmarks.append(dict(fraction=frac,observed_s=a.tolist(),control_s=b.tolist(),
                              interval_difference_s=[float(b[0]-a[1]),float(b[1]-a[0])],
                              advance_at24_midpoints=float((b.mean()-a.mean())*24)))
    out['passage_comparison']=landmarks
    out['sources']=dict(base=src,hashes=hashes,script=sha(Path(__file__)))
    output(folder/'times.json',out)
    for name,g in groups.items():
        x=out[name]
        print(name,'contact',x['contact']['median_R'],'span',x['handoff']['median_span_R'],
              'quiet',x['handoff']['below_005R'],'fraction',x['attach']['median_fraction'])
    for c in checks:
        print('mark',c['offset_frames'],c['n'],c['median_fraction'],c['median_half_s'])
    print(landmarks)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2].isidentifier()
    folder=DEST/sys.argv[2]
    folder.mkdir(parents=True)
    try:
        estimate(sys.argv[1],folder)
    except Exception:
        output(folder/'failure.json',dict(traceback=traceback.format_exc()))
        raise

