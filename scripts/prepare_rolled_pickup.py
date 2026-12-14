"""Only the chopstick scene changes. No replacement output for the unaffected scenes."""
from prepare_arc_pickup import OUT,KEYS,load,save,read,init,build_case,np,arc,apply,project
from foodstateedit.utensils.pinch_view import plan_roll,axes,plan_obstacles
from foodstateedit.video.pickup_finish import finish


def transfer(cam,s,folder):
    assert cam['kind']=='chopsticks'
    base,meta=arc(cam,s,folder)
    result,stats=plan_roll(cam,s,base)
    test=plan_obstacles(cam,s)
    times=np.linspace(15.,32.,545)
    margin=[]
    for t in times:
        m,P,M=result(t)
        tool=apply(P,m['vertices'])
        load_xyz=apply(M,cam['food']['vertices_source'])
        foot=((np.vstack([tool,load_xyz])-cam['origin'])@cam['axes'][:,2])/cam['W']
        margin.append([*test(P,axes(m,cam['W'])),foot.min()])
    stats['neighbour_and_plate_minimum']=np.min(margin,0).tolist()
    assert np.min(margin,axis=0)[:2].min()>0. and np.min(margin,axis=0)[2]>-1.e-7
    save(folder/'grip_view.json',stats)
    print('roll',stats['choice'],stats['neighbour_and_plate_minimum'],flush=True)
    return result,dict(origin=meta,roll=stats['choice'])


def prepare():
    k=KEYS[1]
    assert k.startswith('chopsticks_')
    d=OUT/'roll24'
    init(d,65,24,'Wrist rotation away from grazing contact on both jaws. Same centre, support, light and initial grip.',[k])
    links=OUT/'roll24_links'
    (links/d.name).mkdir(parents=True)
    row=build_case(k,d,links,transfer,finish,approach_from='panel24')
    save(links/'masks.json',{d.name:{k:row}})
    def rgb(arm):
        x=load(OUT/arm/'conditions'/k/'frames.npz')['xor']
        return np.bitwise_xor.accumulate(x,axis=0)
    delta=np.abs(rgb('panel24').astype(np.int16)-rgb(d.name)).mean((1,2,3))
    assert delta[:30].max()==0 and delta[32:].min()>0
    save(d/'delta.json',delta.tolist())
    print(k,'max delta_l1',delta.max(),'end',delta[-1],flush=True)


if __name__=='__main__':
    assert __debug__
    prepare()
