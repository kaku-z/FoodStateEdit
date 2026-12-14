"""Publish matched model decodes. The historical geometry controls remain untouched."""
from intervention_cases import BASE,OUT,DEST,clip,evidence,read,save,cv2,np,sha,NAMES,TYPE,sys

GROUPS={'selection':['roast_fork'],
        'floor':['broccoli_chopsticks','pineapple_chopsticks','potato_chopsticks'],
        'band':['potato_fork','pineapple_spoon','broccoli_chopsticks'],
        'glint':['pineapple_spoon','potato_spoon'],
        'skewer':['potato_fork','pineapple_fork','chicken_fork']}


def setup(group,key):
    if group=='selection':
        x,=[r for r in read(BASE/'sam_pair1/agreement.json') if r['change']]
        assert x['name']=='s04'
        z=read(BASE/'sam_edge1/visibility.json')
        a,b=[j['curves'][-1]['visible'] for j in z['methods']]
        return ('ltx_click','ltx_sam','ltx_sam_carry'),['只用点击','加 food','再调动作'],[
            f"点击选区 {x['old']['px']:,} 像素 · 原动作",f"新选区 {x['chosen']['px']:,} 像素 · 末帧新增区可见 {a} 点",
            f"相同新选区 · 末帧新增区可见 {b} 点"]
    if group=='floor':
        stats=read(BASE/'pinch_floor1/comparison'/key/'summary.json')['scores']
        if key=='potato_chopsticks':
            tags=('ltx_pinch_b','ltx_pinch_c','ltx_floor')
            names=['错开筷尖','扩大接触','重选夹法']
            modes=['motion_b','motion_c','motion_smooth']
        else:
            tags=('ltx_force','ltx_jaws')
            names=['原受力解','重选夹法']
            modes=['force_motion_b','motion_smooth']
        return tags,names,[f"两侧投影均有余量 {stats[s]['metrics']['all']['bilateral_positive']} / 35 帧" for s in modes]
    if group=='band':
        return ('ltx_carry','ltx_band'),['原照片表面','补偿对比'],['保留原照片已有的局部处理','仅在食物可见表面内部增强明暗']
    if group=='glint':
        v=read(BASE/'glint_steel1/summary.json')['cases'][key]
        assert v['outside_psf']==0
        return ('ltx_carry','ltx_glint'),['原反光','场景反射'],['原金属着色，网格与姿态固定',f"勺碗射线中 {v['head_hit']:.1%} 直接遇到食物"]
    assert group=='skewer'
    m=read(BASE/'skewer_view1/summary.json')['results']
    assert {k for k,v in m.items() if v['status']=='accepted'}==set(GROUPS[group])
    return ('ltx_carry','ltx_skewer'),['原叉位','避开纹理'],['保持已有食物运动','改变叉子入场与刺入位置，保持食物位姿']


def main(group):
    out=DEST/group
    out.mkdir()
    entries=[]
    for key in GROUPS[group]:
        tags,headings,info=setup(group,key)
        clips,masks=zip(*[clip(tag,key,out) for tag in tags],strict=True)
        settings=[read(OUT/tag/'settings.json') for tag in tags]
        frozen=[{k:v for k,v in z.items() if k not in ('input','uuid','protocol_sha256')} for z in settings]
        assert all(f==frozen[0] and f['project_hooks']==[] for f in frozen)
        x=[read(BASE/r['path']/'complete.json')['request'] for r in clips]
        if group=='selection':
            assert x[0]!=x[1]==x[2] and np.array_equal(masks[1][0],masks[2][0])
            assert np.count_nonzero(masks[0][0]!=masks[1][0])==read(BASE/'sam_pair1/decisions.json')[3]['delta']
        else:
            assert all(a==x[0] and np.array_equal(masks[0][0],b[0]) for a,b in zip(x,masks,strict=True))
        if group in ('glint','band'):
            assert np.array_equal(masks[0],masks[1])
        food,tool=key.split('_')
        r=evidence(out,key,OUT/(tags[0]+'_input')/key/'first.png',masks,clips,headings,NAMES[food]+' · '+TYPE[tool])
        r.update(info=info)
        print(group,key,r['info'],flush=True)
        entries.append(r)
    save(out/'data.json',entries)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    main(sys.argv[1])
