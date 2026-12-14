"""Offline inspection. Deliver MP4 byte copies. Render controls in a separate folder only."""
from paper_shape_cards14 import *
import subprocess,shutil
from paper_point_view14 import point_records

HTML=ROOT/'scripts/paper_surface14.html'
def loadcsv(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def contour(m):
    shapes,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    assert len(shapes)>0
    return ''.join('M'+' '.join(str(u)+','+str(v) for u,v in c[:,0])+'Z' for c in shapes)

def previews(folder):
    assert not folder.exists()
    folder.mkdir(parents=True)
    geometry={}
    for k in ACTIONS:
        pair=list(controls(k))
        b=bbox(pair[0][1],pair[1][1])
        assert np.array_equal(pair[0][0][:29],pair[1][0][:29])
        src=folder/(k+'.png')
        Image.fromarray(pair[0][0][0]).save(src)
        event=dict(crops=b,site=SITES[k.split('_')[0]][0],input=src.name,views=[])
        for a,(video,lab,digest) in zip(ARMS,pair,strict=True):
            p=folder/(k+'_'+a+'.mp4')
            args=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-video_size','640x480',
                  '-framerate','24','-i','pipe:0','-threads','3','-c:v','libx264','-preset','fast','-crf','12',
                  '-g','12','-pix_fmt','yuv420p','-movflags','+faststart',str(p)]
            subprocess.run(args,check=True,input=video.tobytes())
            size=decode(p,'vace').shape
            assert size==video.shape
            masks=[contour(m==1) for m in lab]
            event['views'].append(dict(arm=a,preview=p.name,sha=sha(p),input_sha=digest,masks=masks))
        geometry[k]=event
        print(k,'control previews',flush=True)
    save(folder/'conditions.json',geometry)
    save(folder/'digest.json',{p.name:sha(p) for p in folder.iterdir()})

def records(model,index):
    src=DEST/(model+'1')
    manifest=read(src/'complete.json')
    assert manifest['plan']==PROTOCOL and manifest['script']==sha(ROOT/'scripts/paper_contour14.py')
    for name,h in manifest['files'].items():
        assert sha(src/name)==h
    comp=P/'supplement'/('lplane' if model=='ltx' else 'vplane')
    assert sha(comp/'cases.csv')==read(comp/'receipt.json')['sha256']['cases.csv']
    shared={(r['key'],int(r['seed'])):r for r in loadcsv(comp/'cases.csv') if r['period']=='mean'}
    arms=collect(SOURCE[model]+(['p14s'] if model=='ltx' else []))
    seq={(r['task']['key'],r['task']['seed'],r['task']['arm']):r for r in arms if r['task']['model']==model and r['task']['arm'] in ROWS}
    assert len(seq)==len(SETS[model])*30
    table={}
    for r in loadcsv(src/'clips.csv'):
        k=r['key'];s=int(r['seed'])
        items=[]
        for a in ROWS:
            clip=seq[k,s,a]
            q=clip['task']
            p=ROOT/clip['raw']
            assert sha(p)==clip['sha']
            if a!='image':
                assert r[a+'_raw']==clip['sha']
                assert r[{'full':'solid_sha','flat':'flat_sha'}[a]]==index[k]['views'][ARMS.index(a)]['input_sha']
            d=clip['source']['10']['late']
            items.append(dict(file=uid(q)+'.mp4',sha=clip['sha'],name=a,src=clip['raw'],D=d['diff'],largest=d['largest']))
        assert len({seq[k,s,a]['task']['prompt'] for a in ROWS})==1
        info={n:float(r[n]) for n in ['G','G0','G_plan','R','xor_px','edge_flat','edge_solid']}
        info.update({n:float(shared[k,s][n]) for n in ['J0','J1','delta_J','shared_delta','single_delta']})
        info.update(items=items,prompt=seq[k,s,'full']['task']['prompt'])
        table.setdefault(k,{})[str(s)]=info
    assert set(table)==set(ACTIONS) and all(len(v)==len(SETS[model]) for v in table.values())
    figures={q['measure']:{k:float(q[k]) for k in ['photo_mean','interval025','interval975']} for q in loadcsv(src/'statistics.csv')}
    return dict(seeds=SETS[model],video=table,summary=figures)

def copy(p,t):
    assert not t.exists()
    shutil.copyfile(p,t)
    assert sha(p)==sha(t)

def catalog(folder,models,src):
    assert sha(ROOT/'docs/PICKUP_CONTOUR_RESPONSE_20261214.md')==PROTOCOL
    assert models in [['ltx'],['ltx','vace']]
    complete='vace' in models
    if complete:
        assert (folder/'index.html').is_file() and len(list((folder/'streams').glob('*.mp4')))==406
    else:
        folder.mkdir()
        (folder/'streams').mkdir()
    dest=folder/'surface'
    dest.mkdir()
    for name,h in read(src/'digest.json').items():
        assert sha(src/name)==h
        if name!='conditions.json':
            copy(src/name,dest/name)
    index=read(src/'conditions.json')
    labels=loadcsv(P/'flat/checks1/geometry.csv')
    assert set(q['key'] for q in labels)==set(ACTIONS)
    for q in labels:
        k=q['key']
        index[k].update(area=float(q['last_area_ratio']),spacing=float(q['last_surface_rms_px']),
                        missed=int(q['no_touch_frames_flat']),gap=float(q['max_separation_lower_W_flat']))
    nested={}
    for model in models:
        m=records(model,index)
        for name in ['clips','statistics','frames']:
            copy(DEST/(model+'1')/(name+'.csv'),dest/(model+'_'+name+'.csv'))
        for items in m['video'].values():
            for clip in items.values():
                for r in clip['items']:
                    p=ROOT/r.pop('src')
                    to=folder/'streams'/r['file']
                    if not complete:
                        copy(p,to)
                    assert sha(to)==r['sha']
        nested[model]=m
    copy(ROOT/'docs/PICKUP_CONTOUR_RESPONSE_20261214.md',dest/'protocol.md')
    copy(P/'flat/checks1/geometry.csv',dest/'geometry.csv')
    point_records(folder,nested)
    copy(ROOT/'docs/PICKUP_INTERNAL_PARALLAX_20261214.md',dest/'parallax.md')
    copy(ROOT/'scripts/paper_point_view14.js',dest/'rays.js')
    catalog=dict(models=nested,setup=index,keys=ACTIONS,full=complete)
    with (dest/'data.js').open('x',encoding='utf-8') as f:
        f.write('const DATA='+json.dumps(catalog,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';\n')
    copy(HTML,folder/'geometry.html')
    print(folder.name,'streams',len(list((folder/'streams').glob('*.mp4'))),'controls',len(list(dest.glob('*.mp4'))))

if __name__=='__main__':
    cv2.setNumThreads(1)
    _,mode,assets,*args=sys.argv
    assert assets.isalnum()
    if mode=='previews':
        assert not args
        previews(DEST/assets)
    else:
        assert mode=='pack' and args[0].isalnum()
        catalog(P/args[0],args[1:],DEST/assets)
