"""Observed change of raw frames along the change of the prescribed input, on the changed support."""
from build_balance import OUT,BASE,open_media,sha,read,save,np,cv2,Image,ImageDraw,crop,viewport,label,clip,sys,NAMES
from ray_sheets import box0

def effect(name):
    out=BASE/('response_'+name)
    out.mkdir()
    job=dict(back='ltx_shell',receiver='ltx_receiver')[name]
    report={}
    for item in read(OUT/(job+'_input')/'protocol.json')['cases']:
        k=item['key']
        info,lab=zip(*[clip(job0,k,out) for job0 in ['ltx_ray',job]],strict=True)
        a,b=[r['receipt'] for r in info]
        assert all(a[f]==b[f] for f in ['first_sha256','case','prompt','seed','tiling','fps','frames','width','height'])
        sources=[OUT/(tag+'_input')/k/'planned.mp4' for tag in ['ltx_ray',job]]+[out/r['clip'] for r in info]
        c=[open_media(p) for p in sources]
        ixs=[30,38,44,50,58,64]
        tile=Image.new('RGB',(1440,813),'#f6f5f0')
        text=ImageDraw.Draw(tile)
        label(text,15,16,NAMES[k.split('_')[0]]+' · 叉取   /   '+dict(back='只改不可见面，保留位姿',receiver='只改物体移走后露出的原位置')[name],23)
        for j,t in enumerate(['原控制','新控制','原成片','新成片']):
            label(text,14,170+183*j,t)
        moments=[]
        for i in range(65):
            ims=[]
            for j,cap in enumerate(c):
                ok,x=cap.read()
                assert ok and x.shape==(576,768,3)
                ims.append(x)
                if i in ixs:
                    xx=95+224*ixs.index(i)
                    if j==0: label(text,xx,57,f'f{i}',17)
                    bounds=viewport(lab,i if name=='back' else 0)
                    tile.paste(crop(x[...,::-1],bounds,220),(xx,90+183*j))
            if i<31:
                continue
            if name=='back':
                support=(lab[0][i]==1)&(lab[1][i]!=1)
            else:
                support=(lab[0][0]==1)&(lab[0][i]==0)
            m=cv2.resize(support.astype('uint8'),(768,576),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
            ci,co,vi,vo=[x[m].astype(float) for x in ims]
            d=co-ci
            y=vo-vi
            moments.append([i,int(m.sum()),float((d*d).sum()),float((d*y).sum()),float((y*y).sum())])
        for cap in c:
            assert not cap.read()[0]
            cap.release()
        tile.save(out/k/'panel.jpg',quality=95,subsampling=0)
        _,n,p,q,r=np.sum(moments,axis=0)
        assert n>0 and p>0 and r>0
        row=dict(frames=moments,pixels=int(n),input_rms=float(np.sqrt(p/(3*n))),raw_rms=float(np.sqrt(r/(3*n))),
                 slope=float(q/p),cos=float(q/np.sqrt(p*r)))
        report[k]=row
        print(k,int(n),*[round(row[v],4) for v in ['input_rms','raw_rms','slope','cos']],flush=True)
    assert len(report)==6
    save(out/'response.json',dict(protocol='f31–64; 768x576, changed silhouette / exposed initial target',cases=report))

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    effect(sys.argv[1])
