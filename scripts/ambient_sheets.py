"""Raw views of the same source as it is uncovered. The crop does not move with the utensil."""
from intervention_cases import BASE,OUT,DEST,viewport,crop,open_media,label,Image,ImageDraw,NAMES,read,save,sha,copy,np,cv2,sys
from ambient_edge_protocol import CASES,RUNS,D

TIMES=[30,34,38,42,46,50,57,64]


def render(mode):
    assert mode in ('ltx','vace')
    data=read(D/(mode+'.json'))['cases']
    if mode=='ltx':
        model='LTX-2.5'
        labels=['原底图','局部过渡','环境补全']
        groups=list(RUNS)
        dim=(576,768,3)
        dest=D
        keys=list(data)
    else:
        model='VACE'
        labels=['原底图','环境补全']
        groups=['ray','ambient']
        dim=(480,640,3)
        dest=DEST/'source_vace'
        dest.mkdir()
        keys=CASES
    rows=[]
    for k in keys:
        out=dest/k
        out.mkdir()
        arr=np.load(BASE/'ray1'/k/'control.npz')
        m=arr['labels']
        box=viewport([m],0)
        title=NAMES[k.split('_')[0]]+' · 叉取'
        src=np.bitwise_xor.accumulate(arr['xor'],axis=0)[0]
        img=Image.new('RGB',(1620,80+146*len(groups)),'#f4f6ef')
        d=ImageDraw.Draw(img)
        label(d,14,10,title+'    /    '+model+'    /    同一个位置，观察食物移开后的原处',19)
        clips=[]
        info=[]
        for j,group in enumerate(groups):
            if mode=='ltx':
                path=OUT/RUNS[group]/'planned'/k/'11'
            else:
                path=OUT/('vace_'+group)/group/k/'11'
            label(d,8,124+146*j,labels[j],17)
            rec=read(path/'complete.json')
            v=path/'raw.mp4'
            assert sha(v)==rec['raw_sha256'] and rec['seed']==11
            cap=open_media(v)
            assert abs(cap.get(cv2.CAP_PROP_FPS)-24)<1.e-5
            for t in range(65):
                ok,x=cap.read()
                assert ok and x.shape==dim
                if t in TIMES:
                    left=112+TIMES.index(t)*188
                    if j==0:
                        label(d,left,48,f'f{t}',16)
                    img.paste(crop(x[...,::-1],box,184),(left,74+146*j))
            assert not cap.read()[0]
            cap.release()
            if mode=='vace':
                dst=out/(group+'.mp4')
                copy(v,dst)
                clips.append(dict(clip=dst.relative_to(dest).as_posix(),receipt=rec))
                info.append(f"原位边缘多出的色差 {data[k][group]['mean'][2]:.2f} / 255")
        img.save(out/('crops.jpg' if mode=='ltx' else 'strip.jpg'),quality=96,subsampling=0)
        if mode=='vace':
            assert all(clips[0]['receipt'][f]==clips[1]['receipt'][f] for f in ('source_sha256','prompt','case','seed','frames','fps'))
            assert clips[0]['receipt']['raw_sha256']!=clips[1]['receipt']['raw_sha256']
            Image.fromarray(src).save(out/'photo.png')
            crop(src,box,352).save(out/'target.png')
            rows.append(dict(key=k,title=title,box=[box.tolist()]*65,labels=labels,clips=clips,info=info,strip=k+'/strip.jpg'))
        print(model,k,box)
    if mode=='vace':
        assert len(rows)==2
        save(dest/'data.json',rows)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    render(sys.argv[1])
