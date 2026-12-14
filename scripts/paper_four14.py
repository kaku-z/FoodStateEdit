"""One local, read-only consumer of a signed run. Never starts or modifies inference."""
from paper_crossmodel14 import *
from paper_portal14 import load_rows,copy_verify
from paper_rgb_planes14 import package
from PIL import Image
import zipfile,os

def build4(out):
    d=P/'cross/all1'
    labels={'ltx':'LTX-2.5','vace':'Wan2.1-VACE 1.3B','wan22':'Wan2.2-VACE-Fun A14B','h3ref':'MiniMax-H3 Ref2VA'}
    z=load_rows(d/'clips.csv')
    assert len(z)==117
    z=[r for r in z if r['model']!='h3fl']
    assert len(z)==104 and all(r['seed']=='11' for r in z)
    out.mkdir()
    (out/'models').mkdir()
    (out/'streams').mkdir()
    (out/'photos').mkdir()
    package(out/'conditions')
    for k,a in photos().items():
        Image.fromarray(a).save(out/'photos'/(k+'.png'))
    template_=template()
    menu={};data=[]
    for r in z:
        model,k,mode=r['model'],r['key'],r['mode']
        assert model in labels and (k,r['arm']) in template_
        q=template_[k,r['arm']]
        assert q['prompt']==r['prompt'] and mode==('planned' if q['control'] else 'photo')
        dish,_,site=info(q)
        assert dish==r['photo'] and site==int(r['site'])
        rel=f'streams/{model}_{k}_{mode}.mp4'
        assert sha(ROOT/r['path'])==r['sha256']
        copy_verify(ROOT/r['path'],out/rel)
        entry=menu.setdefault(model+'/'+k+'/11',dict(dish=dish,target=site,prompt=q['prompt'],entries={}))
        assert entry['prompt']==q['prompt'] and mode not in entry['entries']
        rec=dict(path=rel,n=int(r['frames']))
        assert rec['n']==LENGTH[model]
        for m in ('d','m'):
            v=[float(r[f'{m}_site{i}']) for i in range(3)]
            assert np.isfinite(v).all() and int(r[m+'_first'])==int(v[site]>np.delete(v,site).max())
            rec[m]=v
        entry['entries'][mode]=rec
        data.append({**{name:r[name] for name in ('model','key','mode','photo','site','frames','seed','d_site0','d_site1','d_site2','d_first','m_site0','m_site1','m_site2','m_first','sha256','prompt')},'path':rel})
    assert len(menu)==52 and all(set(x['entries'])=={'planned','photo'} for x in menu.values())
    dumpcsv(out/'models/clips.csv',data)
    assert sha(d/'v1/comparison.mp4')==read(d/'v1/chapters.json')['sha256']
    for name in ['comparison.mp4','chapters.json']:
        copy_verify(d/'v1'/name,out/'models'/name)
    catalog=dict(full=False,labels=labels,keys=FIXED_ORDER,sites=SITES,menu=menu)
    (out/'models/catalog.js').write_text('const CATALOG='+json.dumps(catalog,allow_nan=False)+';',encoding='utf8')
    src=(ROOT/'scripts/paper_matrix14.html').read_text(encoding='utf8')
    left=src.index("  const link=div('a','',$t('双路原速播放")
    right=src.index("$('pairs').append(col)",left)
    src=src[:left]+src[right:]
    assert src.count('models.html')==1
    src=src.replace('href="models.html"','href="models/comparison.mp4" target="_blank"').replace('href="guide.html"','href="#matrix"')
    src=src.replace("'原速播放','Real time','等速再生'","'看对比短片','Play reel','比較動画'")
    (out/'index.html').write_text(src,encoding='utf8')
    f=P/'FoodStateEdit_4way_seed11.zip'
    with zipfile.ZipFile(f,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as arc:
        for p in out.rglob('*'):
            if p.is_file():
                assert not p.is_symlink()
                arc.write(p,'FoodStateEdit/'+p.relative_to(out).as_posix(),compress_type=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(f) as arc:
        assert arc.testzip() is None and len([n for n in arc.namelist() if n.endswith('.mp4')])==105
    print(f.name,sha(f),flush=True)

if __name__=='__main__':
    assert __debug__ and ROOT==Path.cwd() and sys.argv[1:] == ['after-v5']
    log=P/'paper_collect_v5.log'
    err=log.with_suffix('.err')
    print('Await local verified completion',log,flush=True)
    while not any(row.endswith(' collected 406 clips and 406 tracks') for row in log.read_text(encoding='utf8').splitlines()):
        assert 'Traceback (most recent call last)' not in err.read_text(encoding='utf8'),err
        assert time.time()-log.stat().st_mtime < 36*3600,log
        time.sleep(90)
    cv2.setNumThreads(1)
    build4(P/'fourModels')
