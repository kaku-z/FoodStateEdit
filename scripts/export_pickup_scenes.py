"""Factor the three existing development scenes apart from the particular tools once used."""
from prepare_projected_pickup import np, save, sha, KEYS, Path, ROOT, sys
from prepare_native_scene import native_scene

OUT=ROOT/'outputs/pickup_transfer_20261213'


def export(path,s,donors,rgb,target):
    path.mkdir(parents=True)
    state=s['state']
    assert target.shape==(480,640) and target.dtype==bool
    assert donors.shape==(288,384) and donors.dtype==bool
    np.savez_compressed(path/'scene.npz',photo=rgb, target=target, support=donors,
        W=s['W'], distance=s['distance_to_other'], plate=state['T_plate'],
        depth=state['original_depth'], K=state['intrinsics'])
    fields=('vertices_source','faces','observed_faces','bottom_faces','corner_normals_source',
            'top_source','underside_source','source_uv')
    np.savez_compressed(path/'surface.npz',**{k:s['model'][k] for k in fields})
    digest={f:sha(path/f) for f in ('scene.npz','surface.npz')}
    save(path/'identity.json',digest)
    print(path.name,np.sum(target),digest,flush=True)


def main():
    # Test all tool / object assignments including the three development anchors.
    out=OUT/'cross'
    out.mkdir(parents=True)
    ids=['potato','broccoli','pineapple']
    save(out/'protocol.json',dict(photo_to_parent=dict(zip(ids,KEYS,strict=True)),phase='development only',
        arms=['fork','chopsticks','spoon'],baseline='panel24',objects=ids,inputs='pre-existing surfaces and support',
        metrics=['contact feasibility','transport feasibility','visible support','volume and binding errors'],
        note='Geometry and controls only. Failed requests remain failed and are counted. No held-out data.'))
    for key,ident in zip(KEYS,ids,strict=True):
        s,d,donors,rgb,_,mask,_=native_scene(key)
        export(out/'inputs'/ident,s,donors,rgb,mask)


if __name__=='__main__':
    assert __debug__
    main()
