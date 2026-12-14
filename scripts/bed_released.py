"""Report receiver values in the *same* illumination convention as a released native frame."""
from bed_samples import BED, ROOT, read, sha, run, tile, npz, np, argparse
from bed_compare import SOURCE, metrics
from bed_receiver import observations, released_base


def compare(row, folder):
    key = row['key']
    src = SOURCE/(key+'.npz')
    assert read(SOURCE/'summary.json')['cases'][key]['archive'] == sha(src)
    cam = npz(src)
    mask = cam['target']
    obs = observations(cam,cam,cam['plate_donors'])
    methods = ('membrane4','membrane5')
    refs = [released_base(cam,cam['clean'])]
    inputs = {}
    for method in methods:
        base = BED/method
        rec = read(base/'summary.json')['cases'][key]
        p = base/(key+'.npz')
        assert rec['archive'] == sha(p) and rec['inputs']['archive'] == sha(src)
        x = npz(p)
        assert np.array_equal(mask,x['target']) and np.array_equal(x['donor'],obs['trusted'])
        assert np.array_equal(x['clean'][~mask],cam['clean'][~mask])
        refs.append(released_base(cam,x['clean']))
        assert np.array_equal(refs[0][~mask],refs[-1][~mask])
        inputs[method] = sha(p)
    assert sha(ROOT/'scripts/bed_receiver.py') == read(BED/methods[-1]/'method.json')['sha256']
    box = tile([cam['high'],refs[0],refs[-1]],mask,['原照片','原底图 · 已解除旧投影','新底图 · 已解除旧投影'],folder/(key+'.png'))
    items = {}
    for name, image in zip(('ray1',*methods),refs,strict=True):
        items[name] = metrics(image,mask,obs['trusted'],obs['exposed'])
    return dict(key=key, archive=sha(folder/(key+'.png')), inputs=inputs, stats=items, crop=box,
                interpretation='Release=1 with current shadow factored out. Exterior coefficients may exceed 255. '
                               'Only the PNG preview is clamped to 8-bit range.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    tag=parser.parse_args().tag
    assert tag.isalnum()
    run(BED/tag,compare)

