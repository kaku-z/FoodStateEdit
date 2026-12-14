"""Package the exact old/optimized planner inputs consumed by both backends, in one frame convention."""
import sys
import hashlib
from zipfile import ZipFile,ZIP_STORED
from pickup_atlas import D,OUT,SCRIPTS,copy,read,digest,np,cv2,Path,json
from ray_batch import prior
from read_pickup_signals import signals,ltx_rgb


def publish(name):
    dest=D/name
    assert dest.parent==D
    pairs=read(OUT/'vace_ray_input/protocol.json')['pairs']
    assert len(pairs)==11
    dest.mkdir()
    copy(SCRIPTS/'read_pickup_signals.py',dest/'read_pickup_signals.py')
    copy(SCRIPTS/'pickup_signals.md',dest/'README.md')
    cfg=dict(fps=24,seed=11,frame_count=65,shape=[65,480,640,3],labels=['other','food','utensil'],cases={})
    for item in prior():
        key=item['key']
        ref,=[p for p in pairs if p['key']==key]
        folder=dest/key
        folder.mkdir()
        src=Path(item['src'])
        with np.load(src/'surface.npz') as f,np.load(src/'scene.npz') as g:
            np.savez_compressed(folder/'geometry.npz',K=np.diag([5/3,5/3,1.])@g['K'],
              vertices=f['vertices_source'],faces=f['faces'],plate_width=g['W'])
        row=dict(prompt=ref['prompt'],first_rgb_sha256=ref['source'],geometry=digest(folder/'geometry.npz'))
        trial='ltx_extra_input' if key.endswith('_spoon') else 'ltx_transfer_input'
        orient=read(D/'ray1'/key/'orientation.json')
        for arm,group,condition,motion in [('old',Path(item['base']),trial,'old_sha256'),
             ('ray',D/'ray1'/key,'ltx_ray_input','new_sha256')]:
            ltx,=[r for r in read(OUT/condition/'protocol.json')['cases'] if r['key']==key]
            assert ltx['prompt']==ref['prompt']
            assert digest(group/'motion.npz')==orient[motion]
            assert digest(group/'control.npz')==ref[arm]==digest(OUT/'vace_ray_input'/arm/(key+'.npz'))
            for tag in ['motion','control']:
                copy(group/(tag+'.npz'),folder/f'{arm}_{tag}.npz')
            row[arm]=dict(control=ref[arm],motion=orient[motion],ltx_rgb_sha256=ltx['control']['rgb_sha256'])
        cfg['cases'][key]=row
    with (dest/'plans.json').open('x',encoding='utf8') as fp:
        json.dump(cfg,fp,ensure_ascii=False,indent=2)
    summaries=[]
    for ref in pairs:
        key=ref['key']
        a,b=[signals(dest,key,arm) for arm in ['old','ray']]
        assert np.array_equal(a['rgb'][:31],b['rgb'][:31])
        delta=float(np.abs(a['rgb'].astype('int16')-b['rgb']).mean())
        assert delta>0 and abs(delta-ref['delta_l1'])<1.e-9
        for tag,data in [('old',a),('ray',b)]:
            h=hashlib.sha256(ltx_rgb(data['rgb'])).hexdigest()
            assert h==cfg['cases'][key][tag]['ltx_rgb_sha256'],key
        print(key,'delta_l1',round(delta,6),'LTX exact 2/2',flush=True)
        summaries.append(dict(key=key,delta_l1=delta,exposed_px=int(b['uncovered'][-1].sum()),ltx_match=2))
    with (dest/'alignment.json').open('x',encoding='utf8') as fp:
        json.dump(summaries,fp,ensure_ascii=False,indent=2)
    archive=dest.with_suffix('.zip')
    with ZipFile(archive,'x',compression=ZIP_STORED) as z:
        for src in sorted(dest.rglob('*')):
            if src.is_file():
                z.write(src,src.relative_to(dest).as_posix())
    with ZipFile(archive) as z:
        assert z.testzip() is None
    print(archive,archive.stat().st_size,digest(archive))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    publish(sys.argv[1])
