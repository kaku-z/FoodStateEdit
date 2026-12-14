"""Matched LTX interventions. Every file link points to an unmodified model output."""
from build_transfer_gallery import BASE,OUT,copy,sha,inspect_movie,read,save,NAMES,TYPE,csv,np,Path,sys,cv2,json
from PIL import Image, ImageDraw
from ray_sheets import label,viewport,crop


def clip(d,key,out):
    p=OUT/d/'planned'/key/'11'
    file=p/'raw.mp4'
    cond=OUT/(d+'_input')
    protocol=read(cond/'protocol.json')
    row,=[q for q in protocol['cases'] if q['key']==key]
    meta=read(p/'complete.json')
    assert meta in read(OUT/d/'finished.json')
    settings=read(OUT/d/'settings.json')
    assert settings['protocol_sha256']==sha(cond/'protocol.json') and settings['project_hooks']==[]
    folder=BASE/'grid1'/key if d=='ltx_transfer' else BASE/row['from_dir']
    mask=np.load(folder/'control.npz')['labels']
    assert sha(folder/'control.npz')==read(folder/'complete.json')['control_sha256']
    assert meta['raw_sha256']==sha(file) and meta['first_sha256']==sha(cond/key/'first.png')==row['first_sha256']
    assert meta['prompt']==row['prompt'] and [sha(cond/key/'planned.mp4')]==meta['layout_sha256']
    target=out/key/(d+'.mp4')
    copy(file,target)
    inspect_movie(target,768,576)
    return dict(clip=target.relative_to(out).as_posix(),receipt=meta,path=folder.relative_to(BASE).as_posix()),mask


def open_media(path):
    c=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert c.isOpened()
    return c

def contact():
    out=BASE/'balance'
    out.mkdir()
    data=[]
    tags=['原接触','重算接触','叠加转向']
    for item in read(OUT/'ltx_force_input/protocol.json')['cases']:
        k=item['key']
        scene,tool=k.split('_')
        hold=tool=='chopsticks'
        assert tool in ['chopsticks','spoon']
        variant='ltx_transfer' if hold else 'ltx_click'
        versions,labels=zip(*[clip(a,k,out) for a in (variant,'ltx_force','ltx_coupled')],strict=True)
        for field in ['seed','prompt','first_sha256','fps','height','width','frames']:
            assert len({v['receipt'][field] for v in versions})==1
        assert len({tuple(v['receipt']['layout_sha256']) for v in versions})==3
        folders=[BASE/v['path'] for v in versions]
        demand=[BASE/'ray1'/k/'force_before.json' if hold else folders[1]/'force_before.json',
                folders[2]/'force_before.json',folders[2]/'force_after.json']
        forces=[]
        for p in demand:
            r=read(p)
            assert r['mu']==.4 and r['budget_mg']==5. and r['h_W']==.0005
            forces.append(dict(peak=r['peak_required_normal_mg'],infeasible=r['infeasible'],radius=r['radius_W']))
        assert all(not v['infeasible'] and v['peak']<=5 for v in forces[1:])
        name=NAMES[scene]+' · '+TYPE[tool]
        row=dict(key=k,title=name,clips=versions,forces=forces,
            angle=read(folders[-1]/'orientation.json')['angle_deg'],labels=tags)
        c=[open_media(out/v['clip']) for v in versions]
        ids=[12,21,26,30,38,46,55,64]
        canvas=Image.new('RGB',(1568,514),'#f5f6f1')
        b=ImageDraw.Draw(canvas)
        label(b,14,12,name+'      /     LTX-2.5 · seed 11     /     同一张照片与同一种分割条件',19)
        for y,word in enumerate(tags):
            label(b,13,132+y*143,word,17)
        for i in range(65):
            for j,cap in enumerate(c):
                ok,x=cap.read()
                assert ok and x.shape==(576,768,3)
                if i in ids:
                    px=94+ids.index(i)*184
                    if j==0:
                        label(b,px,50,f'f{i}',17)
                    canvas.paste(crop(x[...,::-1],viewport([labels[j]],i),180),(px,78+j*143))
        for cap in c:
            assert not cap.read()[0]
            cap.release()
        canvas.save(out/k/'strip.jpg',quality=96,subsampling=0)
        print(k,forces,flush=True)
        data.append(row)
    assert len(data)==4
    save(out/'runs.json',data)


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    contact()
