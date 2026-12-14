"""Compare separate grip solutions, including the infeasible starting grip."""
from intervention_cases import BASE,OUT,DEST,clip,evidence,read,save,cv2,np,sha


def pinch():
    key='potato_chopsticks'
    out=DEST/'pinch'
    out.mkdir()
    b,c=[read(BASE/'pinch_approach'/v/key/'comparison.json') for v in ['comparison_b','comparison_c']]
    assert b['before']==c['before'] and b['frame0_equal'] and c['frame0_equal']
    specs=[b['before'],b['after'],c['after']]
    assert specs[0]['infeasible'] and not specs[1]['infeasible'] and not specs[2]['infeasible']
    clips,masks=zip(*[clip(name,key,out) for name in ('ltx_transfer','ltx_pinch_b','ltx_pinch_c')],strict=True)
    for meta,spec,m in zip(clips,specs,masks,strict=True):
        assert meta['path']==spec['folder'] and sha(BASE/meta['path']/'control.npz')==spec['control_sha256']
        assert m.shape==(65,480,640) and np.array_equal(m[0],masks[0][0])
    r=evidence(out,key,OUT/'ltx_pinch_c_input'/key/'first.png',masks,clips,
               ['原夹法','错开筷尖','扩大接触'],'土豆角 · 筷夹')
    r.update(info=[f"需要的法向力峰值 {s['peak_required_normal_mg']:.2f} 倍自重 · 超限 {len(s['infeasible'])} 帧" for s in specs])
    print(r['info'])
    save(out/'data.json',[r])


if __name__=='__main__':
    assert __debug__
    cv2.setNumThreads(1)
    pinch()
