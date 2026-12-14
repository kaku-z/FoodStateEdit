"""Package decoded clips for local file:// use. No server, external font, analytics or transcoding."""
from paper_crossmodel14 import *
from PIL import Image
import shutil, os

def load_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def copy_verify(p,t):
    assert p.is_file() and not t.exists(),(p,t)
    shutil.copyfile(p,t)
    assert sha(p)==sha(t),t
def export(folder,stock,plates,reel,out,mode):
    complete=mode=='complete'
    assert mode in ['complete','ltx']
    if complete:
        assert (out/'study.js').is_file() and len(list((out/'streams').glob('*.mp4')))==302
    else:
        out.mkdir()
        (out/'photos').mkdir()
        (out/'streams').mkdir()
        for key,a in photos().items():
            Image.fromarray(a).save(out/'photos'/(key+'.png'))
    assets=out/'models'
    assets.mkdir()
    for photo,a in photos().items():
        assert np.array_equal(a,np.array(Image.open(out/'photos'/(photo+'.png'))))
    summaries=load_rows(folder/'contrasts.csv')
    z=load_rows(folder/'clips.csv')
    before=len(z)
    assert before==(117 if complete else 26)
    copy_verify(folder/'contrasts.csv',assets/'summary.csv')
    if complete:
        more=load_rows(stock/'all.csv')
        copy_verify(stock/'summary.csv',assets/'stock_summary.csv')
        index={r['id']:r['sha256'] for r in z}
        for row in more:
            if row['id'] in index:
                assert row['sha256']==index[row['id']]
            else:
                if row['mode']=='empty':
                    row['mode']='photo'
                z.append(row)
        assert len(z)==208
    keys=FIXED_ORDER
    recs={}
    labels={'ltx':'LTX-2.5','vace':'Wan2.1-VACE 1.3B','wan22':'Wan2.2-VACE A14B','h3ref':'MiniMax-H3'}
    if not complete:
        labels={'ltx':labels['ltx']}
    stream_list=[]
    for r in z:
        ident=r['id']
        model=r['model']
        family={'ltxstock':'ltx','h3fl':'h3ref'}.get(model,model)
        role='stock' if model in ['ltxstock','h3fl'] else r['mode']
        assert family in labels and role in ['stock','planned','photo']
        short='/'.join([family,r['key'],r['seed']])
        if short not in recs:
            recs[short]=dict(dish=r['photo'],target=int(r['site']),prompt=r['prompt'],entries={})
        entry=recs[short]
        assert entry['prompt']==r['prompt'] and role not in entry['entries']
        rel='streams/'+ident+'.mp4'
        path=ROOT/r['path']
        assert sha(path)==r['sha256']
        if complete and model in ('ltx','vace'):
            assert sha(out/rel)==r['sha256'],rel
        else:
            copy_verify(path,out/rel)
        obj=dict(path=rel,sha=r['sha256'],n=int(r['frames']),model=model,
            first=float(r['f0_l1']),local=float(r['f0_local_l1']),duration=int(r['frames'])/24)
        for m in ['d','m']:
            obj[m]=[float(r[m+'_site'+str(i)]) for i in range(3)]
        obj['visible']=float(r['t_visible'])
        entry['entries'][role]=obj
        stream_list.append({**{k:r[k] for k in ['id','part','model','arm','seed','key','prompt','frames','sha256','photo','site',
                'd','d_first','d_site0','d_site1','d_site2','m','m_first','m_site0','m_site1','m_site2','t_visible','f0_l1','f0_local_l1']},'file':rel})
    assert len(set(t['file'] for t in stream_list))==len(z)
    for k,a in recs.items():
        req=['planned','photo']
        if complete and k.split('/')[0] in ('ltx','h3ref'):
            req+=['stock']
        assert set(req)==set(a['entries']),k
        assert len(set(v['n'] for v in a['entries'].values()))==1
    assert len(recs)==(78 if complete else 13)
    dumpcsv(assets/'clips.csv',stream_list)
    for name in labels:
        for suffix in ('.png','.pdf'):
            copy_verify(plates/(name+suffix),assets/(name+suffix))
    timestamps=read(reel/'chapters.json')
    assert sha(reel/'comparison.mp4')==timestamps['sha256']
    copy_verify(reel/'comparison.mp4',assets/'comparison.mp4')
    copy_verify(reel/'chapters.json',assets/'chapters.json')
    data=dict(full=complete,labels=labels,keys=keys,sites=SITES,menu=recs,chapters=timestamps['segments'],
              summary=summaries,seeds={k:([11,23,47] if complete and k=='ltx' else [11]) for k in labels})
    with (assets/'catalog.js').open('x',encoding='utf8') as f:
        f.write('const CATALOG='+json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')+';\n')
    copy_verify(ROOT/'scripts/paper_portal14.html',out/'models.html')
    print(out.name,len(recs),'paired views',len(stream_list),'linked clips',len(list((out/'streams').glob('*.mp4'))),'all raw files')
if __name__=='__main__':
    mode,src,n,plates,reel,d=sys.argv[1:]
    assert all(x.isalnum() for x in sys.argv[1:])
    folder=P/'cross'/src
    export(folder,P/'cross'/n,folder/plates,folder/reel,P/d,mode)
