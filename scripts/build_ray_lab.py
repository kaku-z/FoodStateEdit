"""Publish a paired motion experiment offline. Model clips copied without re-encoding."""
from build_transfer_gallery import BASE, OUT, copy, inspect_movie, sha, NAMES, TYPE, read, save, subprocess, np, cv2, Path, csv, sys, json
from ray_sheets import row_data, pair_files, viewport, crop

SCRIPTS=Path(__file__).resolve().parent

def reels(c, old, new, out):
    dst=out/c
    dst.mkdir()
    masks=[np.load(p/'control.npz')['labels'] for p in [old,new]]
    assert all(m.shape==(65,480,640) for m in masks)
    windows=np.stack([viewport(masks,i) for i in range(65)])
    rects=np.column_stack([windows[:,:2],windows[:,2]-windows[:,0]])
    photo=np.load(old/'control.npz')['xor'][0]
    assert photo.shape==(480,640,3)
    crop(photo,windows[0],256).save(dst/'photo.png')
    movies=[]
    for name,p in zip(('original','turn'),(old,new),strict=True):
        video=dst/(name+'_view.mp4')
        x=np.bitwise_xor.accumulate(np.load(p/'control.npz')['xor'],axis=0)
        assert x.shape==(65,480,640,3) and np.array_equal(x[0],photo)
        subprocess.run(['ffmpeg','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
            '-video_size','640x480','-framerate','24','-i','pipe:0','-an','-c:v','libx264','-threads','3',
            '-pix_fmt','yuv420p','-crf','14','-preset','veryfast','-movflags','+faststart',str(video)],
            input=x.tobytes(),check=True)
        inspect_movie(video,640,480)
        movies.append(video.relative_to(out).as_posix())
    return movies,rects.tolist()


def direct(paths, mode, dst):
    w,h={'ltx':(768,576),'vace':(640,480)}[mode]
    result=[]
    for name,path in zip(('original','turn'),paths,strict=True):
        p=dst/(name+'_'+mode+'.mp4')
        assert sha(path)==read(path.with_name('complete.json'))['raw_sha256']
        copy(path,p)
        inspect_movie(p,w,h)
        result.append(p.relative_to(dst.parent).as_posix())
    return result

def main(label,active):
    assert __debug__ and active in [['ltx'],['ltx','vace']]
    cv2.setNumThreads(1)
    out=BASE/label
    out.mkdir()
    for n in ['index.html','lab.css','lab.js']:
        copy(SCRIPTS/'ray_lab'/n,out/n)
    table=[dict(title='射线偏差 px ↓',precision=2,percent=False),
           dict(title='末帧原面占比',precision=1,percent=True),
           dict(title='持续边缘',precision=1,percent=True)]
    modes={}
    trace={}
    for name in active:
        model={'ltx':'LTX-2.5','vace':'VACE 1.3B'}[name]
        table.append(dict(title=model+' 明暗',precision=3,percent=False))
        modes[name]=model
        trace[name]=read(BASE/('surface_trace/'+name+'.json'))['cases']
    modes['geometry']='三维控制'
    trace['geometry']=read(BASE/'surface_trace/controls.json')['cases']
    notes={k:read(BASE/('ray_notes_'+k+'.json')) for k in active}
    records=[]
    settings={'unit':'6 development photos, 11 planned actions','seed':11,'fps':24,'frames':65,
              'shared_control_frames':[0,30],'method':'ray1','pairs':{}}
    rows=row_data('ray1')
    assert len(rows)==11
    for r in rows:
        k=r['key']
        a=read(r['new']/'orientation.json')
        before,after=[r[n+'_flux'] for n in ('old','new')]
        media={}
        media['geometry'],box=reels(k,r['old'],r['new'],out)
        pairs=[[r['before'],r['after']],[v['frames'][-1]['photo'] for v in [before,after]],
               [v['stable']['edge'] for v in [before,after]]]
        detail=dict(angle_deg=a['angle_deg'],motion=a['motion'],prior_motion=a['old_motion'],
                    motion_sha256=[a['old_sha256'],a['new_sha256']],labels=['original','turn'],
                    control_sha256=[sha(r[n]/'control.npz') for n in ['old','new']])
        curves={}
        common=trace['geometry'][k]['terminal']['support']
        for name in modes:
            kind='control' if name=='geometry' else name
            case=trace[name][k]
            t=case['terminal']
            assert t['support']['pairs_sha256']==common['pairs_sha256'] and common['pairs']>0
            seq=case['persistent']['scores'][kind]['frames']
            assert [q['frame'] for q in seq]==list(range(30,65))
            curves[name]=[[q[l] for q in seq] for l in ['baseline','ray1']]
            if name in active:
                paths=pair_files(k) if name=='ltx' else [OUT/'vace_ray'/tag/k/'11/raw.mp4' for tag in ['old','ray']]
                media[name]=direct(paths,name,out/k)
                receipts=[read(p.with_name('complete.json')) for p in paths]
                assert all(u['seed']==11 and u['case']==k for u in receipts)
                assert receipts[0]['prompt']==receipts[1]['prompt']
                detail[name]=receipts
                pairs.append([t['scores'][kind][l]['score'] for l in ['baseline','ray1']])
        detail['common_support']=common
        settings['pairs'][k]=detail
        excess=False
        if r['tool']=='fork':
            force='锁定刺入深度，未测脱叉'
        else:
            v=[read(r['new']/('force_'+w+'.json'))['peak_required_normal_mg'] for w in ['before','after']]
            detail['peak_force_mg']=v
            excess=max(v)>5
            force=('超出 5 倍预算 · ' if excess else '法向力 / 自重 · ')+f'{v[0]:.2f} → {v[1]:.2f}'
        obs={m:notes[m][k] for m in active}
        obs['geometry']=(f'末帧仍需为 {100*(1-pairs[1][1]):.1f}% 的可见面积补出侧面或背面。'
            +f'原本可见、被餐具挡住的边缘权重从 {100*before["frames"][-1]["edge_tool"]:.1f}% 变为 '
            +f'{100*after["frames"][-1]["edge_tool"]:.1f}%。控制视频仅供观察，网页预览已转码。')
        records.append(dict(key=k,title=NAMES[r['scene']]+' · '+TYPE[r['tool']],photo=k+'/photo.png',
               notes=obs,media=media,box=box,pairs=pairs,curves=curves,deg=r['theta'],force=force,excess=excess,
               count=trace['geometry'][k]['persistent']['support']['pairs']))
        print(k,common['pairs'],flush=True)
    limits='六张照片各用一个种子。勺托用平衡修正版本对照。土豆角、菠萝的旧筷夹超出 5 倍自重的受力预算，仍展示两边结果。工具质感、原处是否残留等需单独看。'
    report=dict(cases=records,columns=table,modes=modes,limits=limits)
    (out/'records.js').write_text('const report='+json.dumps(report,ensure_ascii=False,allow_nan=False)+';',encoding='utf8')
    save(out/'protocol.json',settings)
    with (out/'table.csv').open('x',encoding='utf-8-sig',newline='') as f:
        cw=csv.writer(f)
        cw.writerow(['id','请求','补偿角度']+[col['title']+' '+name for col in table for name in ('原','转向')]+['接触'])
        for r in records:
            cw.writerow([r['key'],r['title'],r['deg']]+[v for pair in r['pairs'] for v in pair]+[r['force']])
    for doc,alias in [('RAY_MOTION','motion'),('VISIBLE_FLUX','separation'),('SURFACE_TRACE','contrast'),('COM_MARGIN','contact')]:
        copy(SCRIPTS.parent/'docs'/(doc+'_20261213.md'),out/(alias+'.md'))
    for name,filename in [('geometry','geometry.jpg'),('video','ltx.jpg')]:
        copy(BASE/'ray1'/(name+'_sheets/all.jpg'),out/filename)
    assert len(list(out.glob('*/*.mp4')))==len(modes)*22
    print(out,len(records),modes)

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:])
