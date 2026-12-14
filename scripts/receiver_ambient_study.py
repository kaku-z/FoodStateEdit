"""Inspect six development fork cameras and compare static prior predictions."""
from bed_samples import BED, ROOT, T, Path, cv2, np, npz, read, sha, save, tile, cases, write_npz, Image
from bed_receiver import observations, released_base
from bed_compare import metrics, Y
from scipy.ndimage import distance_transform_edt as edt
from datetime import datetime, timezone
import sys, os


def archive(folder, code):
    folder.mkdir()
    paths=[ROOT/'scripts'/s for s in code]
    record={f.name:sha(f) for f in paths}
    for f in paths:
        with (folder/(f.name+'.txt')).open('xb') as out:
            out.write(f.read_bytes())
    save(folder/'start.json',dict(utc=datetime.now(timezone.utc).isoformat(),code=record,
            old='bed/membrane5',original='bed/observed2', cases=[x['key'] for x in cases()]))
    return record


def view(x):
    assert np.isfinite(x).all()
    return cv2.applyColorMap(np.clip(np.rint(x*255),0,255).astype('uint8'),cv2.COLORMAP_INFERNO)[...,::-1]


def png(out,rgb):
    assert rgb.dtype==np.uint8 and rgb.shape[2]==3 and rgb.ndim==3
    with out.open('xb') as f:
        Image.fromarray(rgb).save(f,format='PNG')


def retrieve(row):
    key=row['key']
    path=BED/'observed2'/(key+'.npz')
    original=read(BED/'observed2'/'summary.json')['cases'][key]
    photo=Path(row['src'])/'scene.npz'
    assert sha(photo)==original['source']['scene.npz']
    assert sha(path)==original['archive']
    cam=npz(path)
    measured=npz(photo)
    assert np.array_equal(cam['high'],measured['photo']) and np.array_equal(cam['target'],measured['target'])
    assert np.array_equal(cam['original_depth'],measured['depth'])
    pred=BED/'membrane5'/(key+'.npz')
    info=read(BED/'membrane5'/'summary.json')['cases'][key]
    assert sha(pred)==info['archive'] and info['inputs']['archive']==original['archive']
    bed=npz(pred)
    assert np.array_equal(cam['target'],bed['target'])
    assert np.array_equal(cam['clean'][~cam['target']],bed['clean'][~cam['target']])
    assert read(BED/'membrane5'/'method.json')['sha256']==sha(ROOT/'scripts'/'bed_receiver.py')
    for a in [*cam.values(), *bed.values()]:
        a.setflags(write=False)
    return cam,bed,dict(observed=sha(path),bed=sha(pred),inputs=original['source'])


def inspect(row, folder):
    key=row['key']
    cam,bed,src=retrieve(row)
    m=cam['target']
    plate=cam['plate_donors']
    rgb=cam['high']
    b=released_base(cam,bed['clean'])
    donor=bed['donor']
    y,x=np.mgrid[:288,:384]
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],-1)@np.linalg.inv(cam['intrinsics']).T
    h=cv2.resize((rays*cam['original_depth'][...,None]-cam['origin'])@cam['axes'][:,2]/cam['W'],(640,480))
    h0=float(np.median(h[m]))
    colors=np.where(m[...,None],np.array([245,0,80]),rgb*.5)
    colors[donor]=[0,250,230]
    colors[plate]=[210,190,0]
    colors[plate&donor]=[50,235,10]
    var=np.where(m[...,None],np.array([255,0,80]),np.where(cam['region'][...,None],rgb*.24,rgb))
    loc=tile([rgb,b,view(h/h0),colors,var,view(cv2.resize(cam['old_visibility'],(640,480)))],m,
          ['原图','底图','相对高度','样本与选区','已修域','旧投影'],folder/(key+'.png'),zoom=2)
    png(folder/(key+'_full.png'),np.vstack([np.hstack([rgb,view(h/h0)]),np.hstack([colors.astype('uint8'),b.clip(0.,255.).astype('uint8')])]))
    q=np.arange(0.,1.01,.1)
    outer=(edt(~m)<=1.5)&~m
    report=dict(input_hashes=src,region_pixels=int(cam['region'].sum()),mask_pixels=int(m.sum()),crop=loc,
                donor_overlap_plate=int((plate&donor).sum()),donor_count=int(donor.sum()),height_median=h0,
                height_quantiles=np.quantile(h[m],q).tolist(),border_height_quantiles=np.quantile(h[outer],q).tolist(),
                border_released_rgb=np.quantile(b[outer],q,axis=0).tolist(),inside_released_rgb=np.quantile(b[m],q,axis=0).tolist())
    return report



def slice_stats(arr):
    assert arr.ndim==2 and arr.shape[1]==3 and len(arr)>20 and np.isfinite(arr).all()
    P=np.quantile(arr,[.05,.5,.95],axis=0)
    return dict(p05=P[0].tolist(),median=P[1].tolist(),p95=P[2].tolist(),mean=arr.mean(axis=0).tolist())


def boundary(image,m,confidence):
    deltas=[]
    rho=[]
    for axis in range(4):
        region=np.rot90(m,axis)
        rgb=np.rot90(image,axis)
        rel=np.rot90(confidence,axis)
        pair=(~region[:,:-1])&region[:,1:]
        deltas.append(abs((rgb[:,:-1]-rgb[:,1:])[pair]))
        rho.append(rel[:,:-1][pair])
    diff=np.vstack(deltas)
    w=np.concatenate(rho)
    assert len(diff)==len(w) and w.sum()>10.
    return dict(pairs=len(w),total_weight=float(w.sum()),rgb_l1=float(diff.mean()),
                mean_channel_l1=diff.mean(axis=0).tolist(),compatible_l1=float(np.average(diff.mean(1),weights=w)),
                p90_pixel_l1=float(np.quantile(diff.mean(1),.90)))


def compare(row,folder):
    from receiver_ambient import complete_ambient,reflectance
    key=row['key']
    cam,bed,source=retrieve(row)
    m,rgb=cam['target'],cam['high']
    plate=cam['plate_donors']
    result,params,maps=complete_ambient(cam,cam,plate)
    obs=observations(cam,cam,plate)
    assert np.array_equal(obs['trusted'],bed['donor'])
    orig=cam['clean']
    old=bed['clean']
    assert result.shape==old.shape==orig.shape==rgb.shape and result.dtype==old.dtype==np.float32
    assert np.array_equal(orig[~m],result[~m]) and np.isfinite(result).all()
    changed=np.any(old!=result,axis=2)
    assert np.any(result!=orig) and not (changed&~m).any()
    seen=released_base(cam,old)
    prediction=released_base(cam,result)
    ray=released_base(cam,orig)
    assert np.array_equal(seen[~m],prediction[~m])
    released=np.where(m[...,None],maps['raw'],seen)
    box=tile([rgb,seen,prediction],m,['原照片','先前底图 · 解除旧投影','预测底图 · 解除旧投影'],folder/(key+'.png'))
    tile([rgb,view(maps['height']),view(maps['visibility']),released,prediction],m,
            ['原照片','邻物相对高度','半球可见度','照明预测','边界与纹理'],folder/(key+'_evidence.png'),zoom=2)
    _,rel=reflectance(seen,np.array(params['color']))
    results={}
    for name,image in zip(['ray','bed','proposal','final'],[ray,seen,released,prediction],strict=True):
        results[name]=dict(**metrics(image,m,obs['trusted'],obs['exposed']),
                            boundary=boundary(image,m,rel),inside_rgb=slice_stats(image[m]))
    f=folder/(key+'.npz')
    write_npz(f,dict(clean=result,target=m,**maps))
    return dict(archive=sha(f),inputs=source,params=params,crop=box,metrics=results,
                change_from_bed_l1=float(abs(result[m]-old[m]).mean()),changed=int(changed.sum()),
                exterior_changed=int((changed&~m).sum()))


def log_compare(key,report):
    tag=report['params']
    stats=report['metrics']
    print(key,'coef',np.round(tag['fit']['coefficients'],3),
             'vis',np.round(tag['fit']['visibility_quantiles'],3),
             'MAE fit vs constant',round(tag['fit']['log_mae'],3),round(tag['fit']['prior_log_mae'],3),
             'gain',round(tag['reliability']['information_gain'],5),'delta',round(report['change_from_bed_l1'],3),'out',report['exterior_changed'],flush=True)
    for method in ['bed','proposal','final']:
        rec=stats[method]
        print(' ',method,'mean',np.round(rec['inside_rgb']['mean'],1),'edge',round(rec['boundary']['rgb_l1'],2),
               'compatible',round(rec['boundary']['compatible_l1'],2),'Yjump',round(rec['edge_jump']['mean'],2),
               'bend',round(rec['edge_bend']['mean'],2),flush=True)

if __name__=='__main__':
    assert __debug__ and cv2.getNumThreads()==1 and not cv2.ocl.useOpenCL()
    assert len(sys.argv)==3 and sys.argv[1].startswith('ambient') and sys.argv[1].isalnum()
    tag,stage=sys.argv[1:]
    folder=T/tag
    assert stage in ('inspect','compare')
    record=archive(folder,[Path(__file__).name,'receiver_ambient.py','bed_receiver.py','bed_samples.py','bed_compare.py'])
    rows={}
    for row in cases():
        key=row['key']
        rows[key]=inspect(row,folder) if stage=='inspect' else compare(row,folder)
        save(folder/(key+'.json'),rows[key])
        if stage=='compare':
            log_compare(key,rows[key])
    assert all(sha(ROOT/'scripts'/n)==h for n,h in record.items())
    save(folder/'summary.json',dict(cases=rows,code=record))
