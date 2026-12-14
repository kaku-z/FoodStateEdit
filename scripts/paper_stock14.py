"""No-adapter LTX against the empty and planned conditions in the Layout-to-Render pipeline."""
from paper_crossmodel14 import *

def stock():
    idx=[q for q in spec()['table'] if q['model']=='ltx' and q['arm'] in ('image','locate')]
    assert len(idx)==39
    inputs={}
    for group in ['p14s','p14m']:
        inputs.update(read(P/group/'protocol.json')['assets'])
    assert all('\nexit=0 ' in (P/(g+'.log')).read_text('utf8') for g in ('p14n','ct14n'))
    d=P/'p14n_out'
    s=read(d/'settings.json')
    ref=read(P/'p14m_out/settings.json')
    assert s['protocol_sha256']==LOCK and s['script_sha256']==sha(ROOT/'scripts/paper_native_ltx14.py')
    assert s['sdk_sha256']=='9344ccb83aed607cb87159e2d49e109a41eb71890f037f1dc075f754e7da3b2f'
    assert s['loras']==[] and s['layout_stages']==[False,False]
    for name in ('sigmas','torch','num_frames','width','height','guide_frames','guide_strength','frame_rate',
                 'quantization','offload','extra_event_references','project_hooks'):
        assert s[name]==ref[name]
    tr=P/'ct14n'
    t=read(tr/'settings.json')
    assert t['source']==sha(ROOT/'scripts/paper_tracker14.py') and t['script']==sha(ROOT/'scripts/paper_native_tracker14.py')
    old=read(P/'ct14s/settings.json')
    assert all(t[k]==old[k] for k in ('weights','predictor','resize','torch','opencv','lock'))
    for q,r,m in zip(idx,read(d/'finished.json'),read(tr/'finished.json'),strict=True):
        assert q==m['task'] and (q['key'],q['seed'],q['arm'],q['prompt'])==(r['case'],r['seed'],r['arm'],r['prompt'])
        assert r['first_sha256']==inputs[q['photo_path']+'|']['first'] and not r['layout_sha256'] and r['reference_videos']==0
        p=d/r['arm']/r['case']/str(r['seed'])/'raw.mp4'
        assert m['raw_sha256']==sha(p)==r['raw_sha256'] and r==read(p.parent/'complete.json')
        tfile=tr/m['file']
        assert sha(tfile)==m['sha']
        rgb=frames(p,'ltx')
        with np.load(tfile,allow_pickle=False) as points:
            motion=track_metrics(points,q)
        yield dict(raw=p.relative_to(ROOT).as_posix(),task=dict(q,model='ltxstock',prior=''),first=r['first_sha256'],
               sha=sha(p),tracker=tfile.relative_to(ROOT).as_posix(),source=site_metrics(rgb,q),source_elapsed=r['elapsed'],
               motion=motion,motion_elapsed=m['elapsed']),rgb[0].copy()

def main_stock(dest):
    disk=read(P/'disk_audit.json')['cases']
    orig=photos()
    r0=list(stock())
    allrows=collect(['archive','p14s','ct14s','p14m','p14f','p14a','p14r','ct14l'])
    for r in allrows:
        q=r['task']
        if q['model']=='ltx' and q['arm'] in ('image','locate','full','locate3d'):
            r0.append((r,frames(ROOT/r['raw'],'ltx')[0].copy()))
    assert len(r0)==117
    rows=[];details={}
    for r,first in r0:
        a=flatten(r,disk)
        q=r['task']
        a.update(original_errors(orig[a['photo']],first,a['photo'],a['site']))
        a.update(mode='stock' if q['model']=='ltxstock' else ('planned' if q['control'] else 'empty'),prompt=q['prompt'],frames=65)
        rows.append(a)
        details[a['id']]=r
    assert len(details)==117
    book={(a['key'],a['seed'],a['mode']):a for a in rows}
    assert len(book)==117
    levels=[]
    for part,keys in [('choice',CHOICE),('paired',ACTIONS)]:
        for mode in ['stock','empty','planned','empty-stock','planned-stock','planned-empty']:
            aa=mode.split('-')
            report=dict(part=part,mode=mode,actions=len(keys),n=len(keys)*3)
            for field in ['d','m','d_first','m_first','d_refs','d_target','m_refs','m_target','t_visible','f0_l1','f0_local_l1']:
                data=[]
                for key in keys:
                    for seed in [11,23,47]:
                        x=book[key,seed,aa[0]]
                        assert x['prompt']==book[key,seed,'stock']['prompt']
                        y=x[field]-(0 if len(aa)==1 else book[key,seed,aa[1]][field])
                        data.append((x['photo'],key,y))
                by=defaultdict(list)
                for photo,key,v in data:
                    by[photo].append(v)
                report[field]=float(np.mean([np.mean(v) for v in by.values()]))
                if field in ('d_first','m_first'):
                    report[field+'_count']=sum(y for *_,y in data)
            levels.append(report)
            print(part,mode,round(report['d'],2),round(report['m'],2),report['d_first_count'],report['m_first_count'])
    dest.mkdir(parents=True)
    dumpcsv(dest/'all.csv',rows)
    dumpcsv(dest/'summary.csv',levels)
    with (dest/'records.json').open('x') as f:
        json.dump(details,f,allow_nan=False)

if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    main_stock(P/'cross'/sys.argv[1])
