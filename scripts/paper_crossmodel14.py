"""Same photograph / explicit prompt / seed, compared within each backend."""
from paper_effects14 import *
from paper_crossframes14 import NAMES,frames,read_indices,tasks,LENGTH
from hashlib import sha256
import time

FIXED_ORDER=CHOICE+['potato_spoon','broccoli_fork','pineapple_chopsticks','potato_fork','pineapple_fork',
                    'roast_fork','chicken_fork','sausage_fork','broccoli_chopsticks','pineapple_spoon']
EXT_GROUPS={'wan22':('p14z','ct14z'),'h3ref':('p14h','ct14h'),'h3fl':('p14i','ct14h')}
MODELS=['ltx','vace','wan22','h3ref','h3fl']
COUNTS=[26,26,26,26,13]
def template():
    index=tasks(spec()['table'],'p14z')
    others={(q['key'],q['arm']):q for q in spec()['table'] if q['model']=='ltx' and q['seed']==11 and (q['key'],q['arm']) in index}
    assert index.keys()==others.keys() and len(index)==26
    assert all(index[k]['prompt']==others[k]['prompt'] for k in index)
    assert len(set(FIXED_ORDER))==13 and set(FIXED_ORDER)==set(CHOICE+ACTIONS)
    return index

def photos():
    ids=read(P/'disk_audit.json')['cases']
    a={}
    for key in FIXED_ORDER:
        r=ids[key]
        p=ROOT/r['source']
        assert sha(p)==r['sha']
        with np.load(p,allow_pickle=False) as z:
            v=z['xor'][0]
        assert v.shape==(480,640,3) and v.dtype==np.uint8
        if r['photo'] in a:
            assert np.array_equal(a[r['photo']],v)
        a[r['photo']]=v
    assert len(a)==6
    return a

def original_errors(a,b,dish,i):
    ey,ex=np.mgrid[:480,:640]
    assert a.shape==b.shape==(480,640,3)
    err=np.abs(a.astype(np.int16)-b)
    x,y=SITES[dish][i]
    return dict(f0_l1=float(err.mean()),f0_local_l1=float(err[(ey-y)**2+(ex-x)**2<=100].mean()))

def extensions(name):
    run,group=EXT_GROUPS[name]
    assert sha(P/'p14v/protocol.json')=='3fc97b8bbd8b6d330ec5cd4e911e13daede1dba517c01701a82de13c729d8e93'
    a=read(P/'p14v/protocol.json')['assets']
    d=P/(run+'_out')
    settings=read(d/'settings.json')
    assert settings['protocol']==sha(P/'p14v/protocol.json') and settings['common']==sha(ROOT/'scripts/paper_addons14.py')
    assert settings['script']==sha(ROOT/('scripts/paper_wan22_14.py' if name=='wan22' else 'scripts/paper_h3_dtype14.py'))
    assert all('\nexit=0 ' in (P/(g+'.log')).read_text('utf8') for g in (run,group))
    tr=P/group
    z=read(tr/'settings.json')
    assert z['lock']==LOCK and z['script']==sha(ROOT/'scripts/paper_extra_tracker14.py')
    assert z['reader']==sha(ROOT/'scripts/paper_crossframes14.py') and z['source']==sha(ROOT/'scripts/paper_tracker14.py')
    v=read(P/'ct14s/settings.json')
    assert all(z[k]==v[k] for k in ('weights','predictor','torch','opencv','resize'))
    tracks={uid(row['task']):row for row in read(tr/'finished.json') if row['task']['model']==name}
    idx=tasks(spec()['table'],run)
    for o,q in zip(read(d/'finished.json'),settings['tasks'],strict=True):
        assert q==idx.pop((o['case'],o['arm'])) and o['prompt']==q['prompt'] and o['seed']==11
        asset=a[q['photo_path']+'|'+q['control']]
        assert o['source_sha256']==asset['rgb0'] and o['control_sha256']==(asset['control_sha256'] if q['control'] else None)
        task=dict(q,model=name)
        r=tracks.pop(uid(task))
        raw=d/o['arm']/o['case']/'11/raw.mp4'
        assert o['frames']==LENGTH[name] and o['fps']==24 and o['raw_sha256']==r['raw_sha256']==sha(raw)
        assert o==read(raw.parent/'complete.json') and r['task']==task
        if name.startswith('h3'):
            assert o['stages']['evaluations']==11 and o['stages']['condition_rows']>0
            assert o['stages']['packed_initial_sha256']=='cfd8b2c248e5bb5810c050daa730ed0575e7245d0f707944f453103fc5329aab'
            assert settings['noise']['audio']=='3073651fe3c38490c0d99f953e8463afa886d6997717ec5edfa30df8a0471e1f'
        else:
            assert len(o['steps'])==20 and o['output_delta_l1']>0
        label=tr/r['file']
        assert sha(label)==r['sha']
        with np.load(label,allow_pickle=False) as f:
            motion=track_metrics(f,task)
        rgb=frames(raw,name)
        yield dict(task=task,raw=raw.relative_to(ROOT).as_posix(),tracker=label.relative_to(ROOT).as_posix(),
                 sha=sha(raw),first=asset['rgb0'],source=site_metrics(rgb,task),motion=motion,
                 source_elapsed=o['elapsed'],motion_elapsed=r['elapsed']),rgb[0].copy(),o
    assert len(tracks)==0 and not idx

def records(name):
    if name in ('ltx','vace'):
        index=template()
        groups=['archive','p14s','ct14s'] if name=='ltx' else TAGS
        for r in collect(groups):
            q=r['task']
            if q['model']==name and q['seed']==11 and (q['key'],q['arm']) in index:
                path=ROOT/r['raw']
                assert sha(path)==r['sha']
                yield r,frames(path,name)[0].copy(),read(path.parent/'complete.json')
    else:
        yield from extensions(name)

def readouts(name):
    disk=read(P/'disk_audit.json')['cases']
    orig=photos()
    index=template()
    if name=='h3fl':
        index={k:v for k,v in index.items() if not v['control']}
    for r,first,record in records(name):
        q=r['task']
        k=q['key']
        ref=index.pop((k,q['arm']))
        assert q['prompt']==ref['prompt'] and q['seed']==11 and q['part']==ref['part'] and q['model']==name
        a=flatten(r,disk)
        a['mode']='planned' if q['control'] else 'photo'
        if name in EXT_GROUPS:
            a['prior']=''
            assert sha256(orig[a['photo']].tobytes()).hexdigest()==record['source_sha256']
        a.update(original_errors(orig[a['photo']],first,a['photo'],a['site']))
        a['frames']=LENGTH[name]
        a['prompt']=q['prompt']
        yield a,r
    assert not index

def overview(rows,models):
    by={(r['key'],r['model'],r['mode']):r for r in rows}
    assert len(by)==len(rows)
    output=[]
    fields=['d','d_first','d_target','d_refs','m','m_first','m_target','m_refs','t_visible','refs_visible','f0_l1','f0_local_l1']
    for model in models:
        for part,keys in [('choice',CHOICE),('paired',ACTIONS)]:
            for mode in (['photo'] if model=='h3fl' else ['photo','planned','delta']):
                run=[by[k,model,'photo' if mode=='photo' else 'planned'] for k in keys]
                summary=dict(model=model,part=part,mode=mode,n=len(run),photos=len(set(x['photo'] for x in run)))
                for field in fields:
                    v=[x[field]-(by[x['key'],model,'photo'][field] if mode=='delta' else 0) for x in run]
                    groups=defaultdict(list)
                    for x,s in zip(run,v,strict=True):
                        groups[x['photo']].append(s)
                    summary[field]=float(np.mean([np.mean(f) for f in groups.values()]))
                    if field.endswith('_first'):
                        summary[field+'_count']=sum(v)
                    if field in ('d','m'):
                        summary[field+'_action_mean']=float(np.mean(v))
                        summary[field+'_positive']=int(sum(y>0 for y in v))
                output.append(summary)
    return output

def main(dest,models):
    assert __debug__ and models and set(models)<=set(MODELS)
    cv2.setNumThreads(1)
    rows=[]
    details={}
    hashes={}
    for name in models:
        before=len(rows)
        for x,r in readouts(name):
            rows.append(x)
            details[x['id']]=r
            hashes[x['tracks']]=sha(ROOT/x['tracks'])
        assert len(rows)-before==COUNTS[MODELS.index(name)]
    assert len(rows)==len(details)==len(hashes)
    summary=overview(rows,models)
    dest.mkdir(parents=True)
    dumpcsv(dest/'clips.csv',rows)
    dumpcsv(dest/'contrasts.csv',summary)
    with (dest/'trace.json').open('x') as f:
        json.dump(dict(hashes=hashes,details=details,frames={k:read_indices(k).tolist() for k in models}),f,allow_nan=False)
    for x in summary:
        print(x['model'],x['part'],x['mode'],x['n'],'D %+.1f (%d) M %+.1f (%d) f0 L1 %.1f'%
              (x['d'],x['d_first_count'],x['m'],x['m_first_count'],x['f0_l1']))

if __name__=='__main__':
    assert len(sys.argv)>=3 and sys.argv[1].isalnum()
    main(P/'cross'/sys.argv[1],sys.argv[2:])
