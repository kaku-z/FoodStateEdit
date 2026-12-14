"""Same three fork surfaces or receiver fills, with the original video left intact."""
from intervention_cases import BASE,OUT,DEST,clip,evidence,NAMES,copy,read,save,sys,cv2,np


def series(group):
    tags={'relief':['ltx_transfer','ltx_ray','ltx_relief'],
          'ambient':['ltx_ray','ltx_receiver','ltx_ambient']}[group]
    root=DEST/group
    root.mkdir()
    entries=read(OUT/(tags[-1]+'_input')/'protocol.json')['cases']
    count=6 if group=='relief' else sum(q['status']=='distinct' for q in read(BASE/'ambient_admission.json')['rows'])
    assert len(entries)==len(set(r['key'] for r in entries))==count>0
    result=[]
    for req in entries:
        k=req['key']
        food,tool=k.split('_')
        assert tool=='fork'
        c,m=zip(*[clip(tag,k,root) for tag in tags],strict=True)
        assert all(a.shape==(65,480,640) and np.array_equal(a[:31],m[0][:31]) for a in m)
        if group=='relief':
            labels=['原姿态','少露背面','折中转角']
            assert all((a!=m[0]).any() for a in m[1:]) and (m[1]!=m[2]).any()
            w=read(BASE/c[-1]['path']/'frontier.json')
            assert abs(w['gain']-w['retained'])<1e-6 and 0<w['eta']<1
            info=[f'深度误差放大后的分离 {d:.2f} px · 起伏视差 {l:.2f} px'
                  for d,l in (w['old'],w['ray'],w['balanced'])]
            copy(BASE/c[-1]['path']/'control.jpg',root/k/'controls.jpg')
        else:
            labels=['原底图','局部过渡','环境补全']
            assert all(np.array_equal(a,m[0]) for a in m)
            info=[]
            for name in ['ray','bed','ambient']:
                e=read(BASE/'ambient_edges/ltx.json')['cases'][k][name]
                info.append(f"原位边缘多出的色差 {e['mean'][2]:.2f} / 255")
            copy(BASE/'ambient_edges'/k/'crops.jpg',root/k/'crops.jpg')
        row=evidence(root,k,OUT/(tags[-1]+'_input')/k/'first.png',m,c,labels,NAMES[food]+' · 叉取')
        if group=='ambient':
            row['box']=[row['box'][0]]*65
        row.update(info=info)
        result.append(row)
        print(k,*info,flush=True)
    save(root/'data.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    series(sys.argv[1])
