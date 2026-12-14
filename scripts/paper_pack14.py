"""Package only pre-decode conditions recorded in the study lock. No changes to the original models."""
from paper_freeze14 import *
from prepare_transfer_ltx import scale,rgb_layout
from PIL import Image
from shutil import copyfile
import cv2,sys,tarfile

LOCK='30c0329176c3940e4cce1225a5389020c50d6ba16133f6841533895a54ab6fa4'

def control_path(arm,key):
    if arm in ('motion','balanced'):
        return T/'three_clicks'/key/arm
    if arm=='full':
        return T/'coupled1'/key
    if arm in ('a0t0','a1t0','a0t1'):
        return P/'pose'/arm/key
    if arm in ('no_ambient','keep_photo'):
        return P/'source'/arm/key
    assert arm=='flat'
    return P/'flat'/'controls2'/key

def make(tag,groups):
    assert sha(P/'lock.json')==LOCK
    spec=read(P/'lock.json')
    assert len(groups)==len(set(groups))>0 and tag.isalnum() and tag.startswith('p14')
    tasks=[x for x in spec['table'] if x['group'] in groups and not x['prior']]
    assert sum(spec['groups'][k] for k in groups)==len(tasks)>0
    model,={r['model'] for r in tasks}
    f=P/tag
    f.mkdir()
    copyfile(P/'lock.json',f/'lock.json')
    assets={}
    for row in tasks:
        src=row['photo_path']
        key=row['key']
        arm=row['control']
        base=R/src
        assert sha(base.parent/'protocol.json')==spec['protocol_hashes'][base.parent.name.removesuffix('_input')]
        stored,=[e for e in read(base.parent/'protocol.json')['cases'] if e['key']==base.name]
        assert sha(base/'first.png')==stored['first_sha256']
        asset=src+'|'+arm
        if asset in assets:
            assert sha(base/'first.png')==assets[asset]['first']
            continue
        cfg=dict(first=stored['first_sha256'])
        if arm=='':
            assert row['arm'] in ('image','locate','neutral')
            if model=='ltx':
                assets[asset]=cfg
                continue
        z=arm
        if arm=='':
            assert model=='vace'
            z='full' if row['part']=='paired' else 'motion'
        p=control_path(z,base.name)
        inp=p/'control.npz'
        c=read(p/'complete.json')
        assert sha(inp)==c['control_sha256']
        labels=np.load(inp,allow_pickle=False)['labels']
        clip=np.bitwise_xor.accumulate(np.load(inp,allow_pickle=False)['xor'],axis=0)
        assert clip.dtype==labels.dtype==np.uint8 and clip.shape==(65,480,640,3) and labels.shape==clip.shape[:-1]
        assert np.array_equal(scale(clip[0]),np.asarray(Image.open(base/'first.png')))
        assert np.all((labels[28:]==1).sum((1,2))>0) and np.all((labels[28:]==2).sum((1,2))>0)
        cfg.update(control_path=inp.relative_to(ROOT).as_posix(),control_sha256=sha(inp),rgb0=sha256(clip[0].tobytes()).hexdigest())
        if arm in ('full','motion'):
            assert cfg['control_sha256']==stored['condition_sha']
        if arm:
            d=np.abs(clip[1:].astype('int16')-clip[0])
            cfg.update(changed=int((d>0).any(-1).sum()),delta_l1=float(d.mean()))
            assert cfg['changed']>0 and cfg['delta_l1']>0
        if model=='ltx':
            if arm in ('full','motion'):
                info=stored['control']
                assert sha(base/info['file'])==info['sha256']
                cfg.update(file=src+'/'+info['file'],sha256=info['sha256'],rgb_sha256=info['rgb_sha256'])
            else:
                d=f/arm/key
                d.mkdir(parents=True)
                sample=np.stack([scale(im) for im in clip])
                info=rgb_layout(d/'planned.mp4',sample)
                cfg.update(file=(d/info['file']).relative_to(P).as_posix(),sha256=info['sha256'],rgb_sha256=info['rgb_sha256'])
        else:
            assert model=='vace'
            if z=='full':
                file=R/'vace_carry_input'/(base.name+'.npz')
                assert sha(file)==sha(inp)
                cfg.update(file=file.relative_to(R).as_posix())
            else:
                d=f/z
                d.mkdir(exist_ok=True)
                file=d/(base.name+'.npz')
                if file.exists():
                    assert z=='motion' and sha(file)==sha(inp)
                else:
                    copyfile(inp,file)
                    assert sha(file)==sha(inp)
                cfg.update(file=file.relative_to(P).as_posix())
        print(tag,asset,arm,cfg['control_sha256'][:12],flush=True)
        assets[asset]=cfg
    save(f/'protocol.json',dict(tag=tag,lock=LOCK,model=model,groups=groups,assets=assets,tasks=tasks))
    with tarfile.open(P/(tag+'.tar'),'x') as z:
        z.add(f,arcname=tag)
    print(tag,groups,len(tasks),len(assets),sha(f/'protocol.json'),sha(P/(tag+'.tar')))
if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    make(sys.argv[1],sys.argv[2:])
