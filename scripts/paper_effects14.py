"""Paired per-seed contrasts. Report photo-balanced and action-balanced results separately."""
from paper_observations14 import *
from itertools import product
from collections import defaultdict,Counter
import csv

TAGS=('archive','p14s','p14m','p14f','p14a','p14r','p14v','p14w','ct14s','ct14l','ct14v')
SETS={'ltx':SEEDS,'vace':SEEDS[:2]}
ROWS=('image','flat','full')
SS=tuple(SITES)
JOINT={'a0t0':.5,'a1t0':-.5,'a0t1':-.5,'full':.5}
FACTOR={'angle':{'a0t0':-.5,'a0t1':-.5,'a1t0':.5,'full':.5},
        'clock':{'a0t0':-.5,'a0t1':.5,'a1t0':-.5,'full':.5},
        'interaction':{k:2*v for k,v in JOINT.items()}}
WHICH=['d','m','d_first','m_first','d_target','d_refs','m_target','m_refs','t_visible','refs_visible',
       'd6','d14','d_early','m_early','m_corrected','m_visible_only','t_visible_only','onset','fraction5','displ14']
BOOT=np.array(list(product(range(6),repeat=6)),np.int8)
assert BOOT.shape==(46656,6)

def dumpcsv(path,rows):
    assert rows
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def minus(a,b):
    return {a:1,b:-1}

def estimate(items,*,resample=True):
    """items: a sequence of (photo id, action id, seed value). Each action must have a unique photo."""
    items=list(items)
    n=len(items)
    per_action=defaultdict(list)
    per_photo=defaultdict(list)
    for photo,key,y in items:
        if y is not None:
            assert np.isfinite(y)
            per_action[photo,key].append(float(y))
    actions={}
    for (photo,key),values in per_action.items():
        assert key not in actions
        actions[key]=float(np.mean(values))
        per_photo[photo].append(actions[key])
    byphoto={k:float(np.mean(y)) for k,y in per_photo.items()}
    a=np.array(list(byphoto.values()))
    votes=[q for p in per_action.values() for q in p]
    m=len(votes)
    s=dict(n=m,total=n,photos=len(a),actions=len(actions),photo_mean=None,action_mean=None,
           positive_photos=int((a>0).sum()),positive_actions=sum(y>0 for y in actions.values()),
           positive_rows=sum(y>0 for y in votes),interval025=None,interval975=None)
    if m:
        s.update(photo_mean=float(a.mean()),action_mean=float(np.mean(list(actions.values()))))
    if resample and len(a)==6:
        assert set(byphoto)==set(SS)
        draws=a[BOOT].mean(axis=1)
        s['interval025'],s['interval975']=np.quantile(draws,[.025,.975]).tolist()
    return s,actions,byphoto

def timing(rec,r):
    b=28
    with np.load(ROOT/rec['tracker'],allow_pickle=False) as a:
        vis=a['visible'][b:b+15,:9]
        xy=a['tracks'][b:b+15,:9].astype(float)
    shifts=rec['motion']['grid_delta'][b:b+15]
    d=[]
    for j in range(15):
        v=vis[0]&vis[j]
        if v.sum()<5 or shifts[0] is None or shifts[j] is None:
            d.append(None)
        else:
            delta=np.median(xy[j,v]-xy[0,v],axis=0)-np.array(shifts[j])+shifts[0]
            d.append(float(np.linalg.norm(delta)/r))
    out=dict(onset=None,fraction5=None,displ14=None)
    if None in d:
        return dict(**out,timing_note='insufficient_joint_visibility_or_anchors')
    if d[14]<.25:
        return dict(**out,timing_note='small_displacement')
    first=[j for j in range(1,14) if min(d[j:j+2])>=.10]
    if not first:
        return dict(**out,timing_note='no_two_frame_crossing')
    return dict(onset=first[0],fraction5=d[5]/d[14],displ14=d[14],timing_note='ok')

def flatten(rec,disk):
    t=rec['task']
    photo,tool,i=info(t)
    m=rec['motion']
    d=rec['source']['10']['late'];a=m['motion']
    row=dict(id=uid(t),model=t['model'],part=t['part'],arm=t['arm'],photo=photo,tool=tool,key=t['key'],
             seed=t['seed'],prior=t['prior'],site=i,sha256=rec['sha'],path=rec['raw'],tracks=rec['tracker'],
             seconds=rec['source_elapsed'],track_seconds=rec['motion_elapsed'])
    for j in range(3):
        row['d_site'+str(j)]=d['scores'][j]
        row['m_site'+str(j)]=a['scores'][j]
        row['visibility'+str(j)]=m['visible'][j]
        row['visible_dist'+str(j)]=m['visible_only'][j]
    if i is None:
        assert t['arm']=='neutral' and not d['assigned'] and not a['assigned']
        return row
    assert disk[t['key']]['slot']==i and t['arm']!='neutral' and d['assigned'] and a['assigned']
    for z,s in [('d',d),('m',a)]:
        row.update({z:s['diff'],z+'_first':s['largest'],z+'_target':s['target'],z+'_refs':s['other'],z+'_margin':s['margin']})
    vi=m['visible_only']
    row.update(t_visible=m['visible'][i],refs_visible=float(np.delete(m['visible'],i).mean()),t_visible_only=vi[i],
               m_visible_only=vector(vi,i)['diff'] if None not in vi else None,
               m_corrected=m['corrected']['diff'] if m['corrected'] is not None else None,
               d6=rec['source']['6']['late']['diff'],d14=rec['source']['14']['late']['diff'],
               d_early=rec['source']['10']['early']['diff'],m_early=m['early']['diff'])
    if t['part']=='paired':
        row.update(timing(rec,disk[t['key']]['radius']))
    return row

def lookup(rows,part,model):
    box={(q['key'],q['seed'],q['arm']):q for q in rows if q['part']==part and q['model']==model}
    assert len(box)==sum(q['part']==part and q['model']==model for q in rows)
    return box

def matches(book,key,seed,weights,field):
    r=[book[key,seed,a] for a in weights]
    assert all(z['key']==key and z['seed']==seed and z['photo']==r[0]['photo'] and z['site']==r[0]['site'] for z in r)
    if any(z[field] is None for z in r):
        return None
    return sum(float(w)*book[key,seed,a][field] for a,w in weights.items())

def groups(model):
    yield 'main',SETS[model],{**{a:{a:1} for a in ROWS},'full-image':minus('full','image'),
                'full-flat':minus('full','flat'),'flat-image':minus('flat','image')}
    if model=='ltx':
        yield 'factor',[11],{**{a:{a:1} for a in JOINT},'full-a0t0':minus('full','a0t0'),**FACTOR,
            'full-a0t1':minus('full','a0t1'),'full-a1t0':minus('full','a1t0')}
        yield 'source',[11],{'keep_photo':{'keep_photo':1},'no_ambient':{'no_ambient':1},'full':{'full':1},
                'full-no_ambient':minus('full','no_ambient'),'full-keep_photo':minus('full','keep_photo')}
    else:
        assert model=='vace'
        yield 'factor',[11],{'a0t0':{'a0t0':1},'full':{'full':1},'full-a0t0':minus('full','a0t0')}

def tables(rows,models,stages):
    stats=[];action=[];photo=[]
    for model in models:
        book=lookup(rows,'paired',model)
        for part,seeds,contrasts in groups(model):
            if part not in stages:
                continue
            for name,coeff in contrasts.items():
                for field in WHICH:
                    v=[(k.split('_')[0],k,matches(book,k,s,coeff,field)) for k in ACTIONS for s in seeds]
                    assert len(v)==len(seeds)*10
                    summary,by_action,by_photo=estimate(v,resample=len(coeff)>1)
                    tag=dict(model=model,part=part,contrast=name,metric=field)
                    stats.append(dict(**tag,**summary))
                    action.append(dict(**tag,**by_action))
                    photo.append(dict(**tag,**by_photo))
    return stats,action,photo

def select(rows,models):
    stats=[];matrix=[]
    for model in models:
        book=lookup(rows,'choice',model)
        seedset=SEEDS if model=='ltx' else [11]
        for arm in ['locate','locate3d','click','turn','neutral']:
            keys=CHOICE if arm!='neutral' else ['unassigned']
            for key in keys:
                r=[book[key,s,arm] for s in seedset]
                z={m+str(i):float(np.mean([a[m+str(i)] for a in r])) for m in ('d_site','m_site','visibility') for i in range(3)}
                matrix.append(dict(model=model,arm=arm,selected=key,seeds=len(seedset),**z))
        modes={a:{a:1} for a in ['locate','locate3d','click','turn']}
        modes.update({'locate3d-locate':minus('locate3d','locate'),'turn-click':minus('turn','click'),
                      'locate3d-click':minus('locate3d','click')})
        for name,coeff in modes.items():
            for field in WHICH[:-3]:
                data=[('broccoli',k,matches(book,k,s,coeff,field)) for k in CHOICE for s in seedset]
                info,means,_=estimate(data,resample=False)
                stats.append(dict(model=model,contrast=name,metric=field,n=info['n'],total=info['total'],
                    mean=info['action_mean'],positive=info['positive_rows'],**means))
    return stats,matrix

def out_csv(dest,base,rows):
    summary,actions,photos=rows
    dumpcsv(dest/(base+'.csv'),summary)
    dumpcsv(dest/(base+'_actions.csv'),actions)
    dumpcsv(dest/(base+'_photos.csv'),photos)

def results(dest):
    items=collect(TAGS)
    assert len(items)==262 and [q['task'] for q in items]==spec()['table']
    for item in items:
        assert 'motion' in item
    disk=read(P/'disk_audit.json')
    assert disk['lock']==LOCK
    rows=[flatten(q,disk['cases']) for q in items]
    models=['ltx','vace']
    valid=Counter((r['model'],r['part']) for r in rows)
    assert valid=={('ltx','choice'):39,('ltx','paired'):140,('vace','choice'):13,('vace','paired'):70}
    stat=tables(rows,models,{'main','factor','source'})
    single,mat=select(rows,models)
    assert len(stat[0])==(6*2+10+3+5)*len(WHICH)
    dest.mkdir()
    dumpcsv(dest/'movies.csv',rows)
    out_csv(dest,'estimates',stat)
    dumpcsv(dest/'choice.csv',single)
    dumpcsv(dest/'choice_matrix.csv',mat)
    save(dest/'summary.json',dict(locks=LOCK,n=len(rows),archive=sum(bool(q['prior']) for q in rows),script=sha(Path(__file__)),
         by_condition=[dict(model=mo,part=pa,n=n) for (mo,pa),n in valid.items()],
         missing={x:sum(r[x] is None for r in rows if r['part']=='paired') for x in WHICH},
         time_notes=dict(Counter(q['timing_note'] for q in rows if q['part']=='paired')),
         main=[q for q in stat[0] if q['part']=='main' and q['metric'] in ('d','m','d_first','m_first')],
         files={p.name:sha(p) for p in dest.glob('*.csv')}))
    print(dest,len(rows),'movies',len(stat[0]),'descriptors')

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2 and sys.argv[1].isalnum()
    results(P/sys.argv[1])
