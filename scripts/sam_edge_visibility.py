"""Decompose visibility on the edge points added by corroboration with the food prompt."""
from sam_decoded_effect import BASE,PLANS,ROOTS,FR,band,load,read,sha,save,Image,ImageDraw,label,crop,st,Path,np,cv2,sys
from visible_flux import hits
from carry_contrast import track

def report(src,new,out):
    out.mkdir()
    a=load(src/'basis.npz')
    manifest=read(src/'binding.json')
    assert sha(src/'basis.npz')==manifest['cache'] and sha(src/'plan.json')==manifest['spec']
    p=read(src/'plan.json')
    assert p['poses'][1]==sha(PLANS[1]/'motion.npz')
    ids,data=st.scene(ROOTS[1]/'inputs/s04')
    K,W,V,F,obs,bottom,bg,core,X,weights=data
    idx=a['idx']
    assert np.array_equal(a['core'],core>0) and np.array_equal(a['recovered'][core>0],idx)
    assert (X[:,2]>0).all() and idx.any()
    rec=read(new/'complete.json')
    assert sha(new/'control.npz')==rec['control_sha256'] and rec['request']==ids
    assert rec['prior_control_sha256']==p['plans'][1] and sha(new/'motion.npz')==rec['pose_sha256']
    raw=load(new/'control.npz')
    assert (raw['labels'][:29]==a['labels'][1,:29]).all()
    changes=track(data,new,rec['pose_sha256'],raw['labels'],28)
    paths=PLANS[1],new
    movies=[np.bitwise_xor.accumulate(load(f/'control.npz')['xor'],axis=0) for f in paths]
    assert np.array_equal(movies[0][:29],movies[1][:29])
    traces=[]
    for f,(uv,active,guard) in zip(paths,[(a['uv'],a['active'],a['safe']),changes],strict=True):
        m=load(f/'motion.npz')
        curves=[]
        for j,t in enumerate(st.FRAMES):
            M,P,U=m['material_poses_camera'][t],m['poses_camera'][t],m['tool_vertices'][t]
            q=uv[j,idx]
            poi=st.apply(M,X[idx])
            assert np.max(abs(st.project(poi,K)-q))<1.e-8
            z=hits(st.apply(M,V),F,K,q)[0]
            ztool=hits(st.apply(P,U),m['tool_faces'],K,q)[0]
            cm=z<=bg[q[:,1].astype(int),q[:,0].astype(int)]+.001*W
            face=poi[:,2]-z<=1.e-8*W
            seen=cm&face&(z<=ztool)
            assert np.array_equal(seen,active[j,idx])
            curve=dict(t=int(t),self_hidden=int((~face).sum()),receiver_hidden=int((~cm&face).sum()),
                       fork_hidden=int((face&cm&~seen).sum()),visible=int(seen.sum()),safe=int(guard[j,idx].sum()))
            assert sum(curve[w] for w in ['self_hidden','receiver_hidden','fork_hidden','visible'])==idx.sum()
            curves.append(curve)
        summary={k:float(np.mean([z[k] for z in curves[-17:]])) for k in curves[-1] if k!='t'}
        print(f.name,'mean48_64',summary,'end',curves[-1],flush=True)
        traces.append(dict(stage=f.relative_to(BASE).as_posix(),pose=sha(f/'motion.npz'),summary=summary,curves=curves))
    save(out/'visibility.json',dict(early=manifest,method_sha=sha(Path(__file__)),added_inside=int(a['recovered'].sum()),core=int(idx.sum()),methods=traces))
    page=Image.new('RGB',(1724,988),'#f5f5ed')
    dr=ImageDraw.Draw(page)
    label(dr,24,19,'FOODSTATEEDIT     /     SAM3     /     由照片表面出发的跟踪',20,'#115b56',True)
    label(dr,24,62,'选回来的一条焦边，抬起后还看得到多少？',33,'#143f41',True)
    label(dr,24,119,'每列同一时刻。第三、四行用青色标出按深度判断仍能从相机看见的新增表面点。按原图位置计数。',20)
    for j,t in enumerate([30,38,44,50,56,64]):
        x=168+256*j
        label(dr,x,168,'f'+str(t),18)
        b=band((a['labels'][1,t]==1)|(raw['labels'][t]==1))
        for k,(uv,active,guard) in enumerate([(a['uv'],a['active'],a['safe']),changes]):
            im=movies[k][t]
            display=im.copy()
            pos=uv[t-30][active[t-30]&idx].astype(int)
            display[pos[:,1],pos[:,0]]=[0,255,194]
            for row,frame in enumerate([im,display]):
                y=202+191*k+392*row
                page.paste(crop(frame,b,246),(x,y))
                if not j:
                    label(dr,20,y+66,['原转向','联合调整'][k],20,'#135f58',True)
                    label(dr,20,y+102,['控制原图','点位示意'][row],17)
    page.save(out/'appearance.jpg',quality=97,subsampling=0)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    cv2.setNumThreads(1)
    report(*(BASE/path for path in sys.argv[1:]))
