"""Audit and aggregate the VACE input-format supplement independently of the primary result files."""
from paper_effects14 import *
from paper_moving14 import evidence

STUDY=P/'formats'
FORMATS=['image','outline','gray','full','flat']
def extra_records():
    lock=spec()
    proto=P/'p14x/protocol.json'
    layout=read(proto)
    assert layout['lock']==sha(P/'p14x/lock.json')==LOCK
    assert layout['extension']==sha(ROOT/'docs/PICKUP_VACE_INPUTS_20261214.md')
    assert layout['script']==sha(ROOT/'scripts/paper_formats_prepare14.py')
    assert sha(P/'p14x/inputs_f51.png')==layout['panel']
    ctrls=[t for t in lock['table'] if t['model']=='vace' and t['part']=='paired' and t['arm']=='full']
    assert layout['tasks']==[dict(t,arm=a,group='formats',control=a,prior='') for t in ctrls for a in ['outline','gray']]
    assert len(layout['tasks'])==40
    for tag in ('p14x','ct14x'):
        assert '\nexit=0 ' in (P/(tag+'.log')).read_text('utf8')
    render=P/'p14x_out'
    measures=P/'ct14x'
    r=read(render/'settings.json')
    base=read(P/'p14v_out/settings.json')
    assert r['script']==sha(ROOT/'scripts/paper_formats_vace14.py') and r['protocol']==sha(proto)
    assert r['backend']==base['backend'] and r['seeds']==base['seeds']==[11,23]
    assert r['reference_11']==base['reference_11']
    x=read(measures/'settings.json')
    previous=read(P/'ct14v/settings.json')
    for name in ('lock','predictor','weights','resize','opencv','torch'):
        assert x[name]==previous[name]
    assert x['script']==sha(ROOT/'scripts/paper_formats_tracker14.py') and x['groups']==['p14x']
    assets=read(P/'p14v/protocol.json')['assets']
    for t,c,a in zip(layout['tasks'],read(render/'finished.json'),read(measures/'finished.json'),strict=True):
        k=t['key']
        v=layout['assets'][t['photo_path']+'|'+t['arm']]
        orig=assets[t['photo_path']+'|full']
        assert v['parent']==orig['control_sha256']==sha(T/'coupled1'/k/'control.npz')
        assert v['trace']==sha(P/'p14x'/(k+'.json'))
        assert v['rgb0']==orig['rgb0']==c['source_sha256'] and c['control_sha256']==v['control_sha256']
        assert v['changed']>0 and v['delta_l1']>0
        assert t==a['task'] and (c['arm'],c['case'],c['prompt'],c['seed'])==(t['arm'],k,t['prompt'],t['seed'])
        raw=render/c['arm']/k/str(c['seed'])/'raw.mp4'
        assert c==read(raw.parent/'complete.json') and c['frames']==65 and c['fps']==24
        assert c['raw_sha256']==a['raw_sha256']==sha(raw) and raw.as_posix().endswith('/'+a['raw'])
        track=measures/a['file']
        assert sha(track)==a['sha']
        with np.load(track,allow_pickle=False) as z:
            assert int(z['visible'][55:,:27].sum())==a['visible_items']
            metrics=track_metrics(z,t)
        rgb=decode(raw,'vace')
        d=site_metrics(rgb,t)
        yield dict(task=t,raw=raw.relative_to(ROOT).as_posix(),sha=sha(raw),source=d,motion=metrics,
             source_elapsed=c['elapsed'],motion_elapsed=a['elapsed'],tracker=track.relative_to(ROOT).as_posix())

def supplemental():
    x=read(STUDY/'manifest.json')
    assert x['lock']==LOCK and x['script']==sha(Path(__file__))
    assert sha(STUDY/'records.json')==x['hashes']['records.json']
    clips=read(STUDY/'records.json')
    assert len(clips)==40
    return clips

def build():
    assert not STUDY.exists()
    main=collect(TAGS)
    assert len(main)==262
    match=[q for q in main if q['task']['model']=='vace' and q['task']['arm'] in ROWS]
    assert len(match)==60
    disk=read(P/'disk_audit.json')['cases']
    added=list(extra_records())
    assert len(added)==40
    seen={}
    for group in ('first','vace'):
        points=read(P/'order'/group/'measurements.json')
        assert points['lock']==LOCK and points['script']==sha(ROOT/'scripts/paper_moving14.py')
        for p in points['rows']:
            assert p['id'] not in seen
            seen[p['id']]=p
    frames={}
    for rec in added:
        q=uid(rec['task'])
        assert q not in seen
        seen[q],frames[q]=evidence(rec)
        print(q,'ok',flush=True)
    rows=[{**flatten(a,disk),**seen[uid(a['task'])]} for a in match+added]
    book=lookup(rows,'paired','vace')
    assert len(book)==len(rows)==100
    cuts={a:{a:1} for a in FORMATS}
    for a,b in [('outline','image'),('gray','outline'),('full','gray'),('full','outline')]:
        cuts[a+'-'+b]=minus(a,b)
    overall=[];action=[];photo=[]
    for name,w in cuts.items():
        fields=[*WHICH,'H','W','unweighted','H0']
        for f in fields:
            vals=[(k.split('_')[0],k,matches(book,k,s,w,f)) for k in ACTIONS for s in SETS['vace']]
            stat,by_action,by_photo=estimate(vals,resample=len(w)>1)
            unit=dict(model='vace',part='formats',contrast=name,metric=f)
            overall.append(dict(**unit,**stat))
            action.append(dict(**unit,**by_action))
            photo.append(dict(**unit,**by_photo))
    STUDY.mkdir()
    dumpcsv(STUDY/'all.csv',rows)
    out_csv(STUDY,'effects',(overall,action,photo))
    save(STUDY/'records.json',added)
    save(STUDY/'motion_frames.json',frames)
    save(STUDY/'manifest.json',dict(lock=LOCK,script=sha(Path(__file__)),protocol=sha(P/'p14x/protocol.json'),
         hashes={p.name:sha(p) for p in STUDY.iterdir()}))
    print(len(rows),len(overall),flush=True)

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==1
    cv2.setNumThreads(1)
    build()
