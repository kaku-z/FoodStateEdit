"""One changed grasp. Keep other utensils bit-identical to the illuminated control."""
from shutil import copyfile,copytree
import sys
from prepare_yield_pickup import (OUT,KEYS,init,save,read,build_case,develop)
from prepare_projected_pickup import sha
from foodstateedit.video.pickup_radiance import illumination
from foodstateedit.utensils.equilibrium_pinch import equilibrium


def prepare(name):
    assert name in ('clear24','legible24')
    def motion(cam,s,folder):
        return develop(cam,s,folder,press=lambda c:equilibrium(c,s,name=='legible24'))
    src=OUT/'radiant24'
    dst=OUT/name
    goal=' Physical balance and visible contact.' if name=='legible24' else ' Physical balance.'
    init(dst,65,24,'Avoid occupied columns while carrying load under gravity and inertia. Unchanged spoon and fork from radiant24.'+goal)
    links=OUT/(name+'_links')
    (links/dst.name).mkdir(parents=True)
    reference=read(OUT/'radiant24_links/masks.json')['radiant24']
    rows={}
    for k in KEYS:
        if k.startswith('chopsticks_'):
            rows[k]=build_case(k,dst,links,motion,illumination)
            assert rows[k]['layout_sha256']!=reference[k]['layout_sha256']
            continue
        assert k.startswith(('spoon_','fork_'))
        for folder in ('conditions','diagnostics'):
            copytree(src/folder/k,dst/folder/k)
        copyfile(OUT/'radiant24_links/radiant24'/(k+'.npz'),links/dst.name/(k+'.npz'))
        rows[k]=reference[k]
    for k in KEYS:
        meta=read(dst/'conditions'/k/'condition.json')
        assert meta['layout_sha256']==rows[k]['layout_sha256']
        assert meta['archive_sha256']==sha(dst/'conditions'/k/'frames.npz')
        assert rows[k]['sha256']==sha(links/dst.name/(k+'.npz'))
        print(k,rows[k]['layout_sha256'])
    save(links/'masks.json',{dst.name:rows})


if __name__=='__main__':
    assert __debug__
    prepare(sys.argv[1])
