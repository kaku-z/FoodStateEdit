"""Generate the conservative reveal flag, keeping the actual RGB cache untouched."""
from prepare_projected_pickup import OUT,KEYS,sys,read,load,save,sha,np
from foodstateedit.video.pickup_reveal import reveal_condition


def run(stage,control):
    dest=OUT/stage
    dest.mkdir()
    assert (stage,control) in (('reveal384','transfer'),('reveal640','native640'))
    meta=dict(arm=stage,control=control,keys=KEYS,frames=33,fps=12,seeds=[11,23],
              intervention='binary retain bit only in exposed, unoccluded original footprint',cases={})
    for k in KEYS:
        src=OUT/control/'conditions'/k
        layers=load(src/'layers.npz')
        tr=load(src/'trajectory.npz')
        mask,info=reveal_condition(layers['labels'],layers['target'],int(tr['load_attached'].argmax()))
        np.savez_compressed(dest/(k+'.npz'),known=mask)
        info.update(mask_sha256=sha(dest/(k+'.npz')),parent_sha256=read(src/'condition.json')['layout_sha256'])
        print(stage,k,info['first_effective'],info['protected_pixels'][16::4],info['mask_delta_elements'],flush=True)
        meta['cases'][k]=info
    save(dest/'reveal.json',meta)


if __name__=='__main__':
    assert __debug__
    run(sys.argv[1],sys.argv[2])
