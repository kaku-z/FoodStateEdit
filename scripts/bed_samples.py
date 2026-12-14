"""Reproduce the six development fork receivers before rendering any new controls."""
from pathlib import Path
from hashlib import file_digest
from datetime import datetime, timezone
import argparse
import os
import sys
import json
import traceback

sys.dont_write_bytecode = True
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from ray_batch import ROOT, T, prior

BED = T / 'bed'
sys.path.insert(0, str(ROOT))
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def read(p):
    return json.loads(p.read_text('utf-8'))


def save(p, data):
    with p.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)


def sha(p):
    with p.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def npz(p):
    with np.load(p, allow_pickle=False) as d:
        return dict(d)


def write_npz(p, arrays):
    with p.open('xb') as f:
        np.savez_compressed(f, **arrays)


def cases():
    rows = [r for r in prior() if r['key'].endswith('_fork')]
    assert len(rows) == len(set(r['src'] for r in rows)) == 6
    return sorted(rows, key=lambda x: ['chicken', 'roast', 'potato', 'broccoli', 'pineapple', 'sausage'].index(x['key'].split('_')[0]))


def tile(arrays, target, labels, out, *, zoom=2):
    """A native-coordinate figure. Same centre and pixels across all data panels."""
    assert len(arrays) == len(labels) >= 2 and target.dtype == bool and target.shape == (480, 640)
    y, x = np.nonzero(target)
    span = int(max(np.ptp(y), np.ptp(x)))
    size = max(148, span + 2*max(25, int(.25*span)))
    i = int(np.clip((y.min()+y.max()+1-size)//2, 0, 480-size))
    j = int(np.clip((x.min()+x.max()+1-size)//2, 0, 640-size))
    step = size * zoom
    w, h = len(arrays) * (step + 10) + 10, step+50
    plate = Image.new('RGB', (w, h), '#f5f4f0')
    text = ImageDraw.Draw(plate)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
    for n, (arr, label) in enumerate(zip(arrays, labels, strict=True)):
        assert arr.shape == (480, 640, 3) and np.isfinite(arr).all()
        region = arr[i:i+size, j:j+size]
        rgb = np.rint(region).clip(0, 255).astype(np.uint8)
        x0 = 10 + n*(step+10)
        text.text((x0, 9), label, fill='#203f46', font=font)
        plate.paste(Image.fromarray(rgb).resize((step, step), Image.Resampling.NEAREST), (x0, 40))
    with out.open('xb') as f:
        plate.save(f, format='PNG')
    return [j, i, size, size]


def reconstruct(row, folder):
    from foodstateedit.video.pickup_illumination import shadow_fraction, plate_camera
    from foodstateedit.video.pickup_radiance import gaussian_directions
    from foodstateedit.video.pickup_receiver import plate_log_shadow
    from foodstateedit.video.pickup_unseen import support
    from foodstateedit.video.contour_render import raster_depth_normal
    from foodstateedit.utensils.contact_actions import smooth
    src, key = Path(row['src']), row['key']
    old = T / 'ray1' / key
    rec = read(old / 'complete.json')
    assert rec['request'] == read(src / 'identity.json') == {k: sha(src/k) for k in ('scene.npz', 'surface.npz')}
    assert rec['tool'] == 'fork' and rec['control_sha256'] == sha(old / 'control.npz')
    assert read(old / 'orientation.json')['new_sha256'] == sha(old / 'motion.npz')
    scene, mesh = npz(src/'scene.npz'), npz(src/'surface.npz')
    photo, mask, W = scene['photo'], scene['target'], float(scene['W'])
    assert mask.shape == (480, 640) and mask.dtype == bool and photo.shape == (*mask.shape, 3) and photo.dtype == np.uint8
    assert scene['depth'].shape == scene['support'].shape == (288, 384) and scene['support'].dtype == bool
    assert np.isfinite(scene['depth']).all() and W > 0
    state = dict(intrinsics=scene['K'], T_plate=scene['plate'], original_depth=scene['depth'])
    bottom = mesh['faces'][mesh['bottom_faces']]
    def project(w, h):
        K = np.diag([w/384, h/288, 1.]) @ scene['K']
        return np.isfinite(raster_depth_normal(mesh['vertices_source'], bottom, K, w, h)[0])
    assert np.array_equal(project(640, 480), mask)
    low = project(384, 288)
    y, x = np.mgrid[:288, :384]
    rays = np.stack([x+.5, y+.5, np.ones_like(x)], -1) @ np.linalg.inv(scene['K']).T
    o, n = scene['plate'][:3, 3], scene['plate'][:3, 2]
    state['after_depth'] = np.where(low, (o@n)/(rays@n), scene['depth'])
    origin, axes, recv, _ = plate_camera(state, W, low)
    donors = cv2.resize(scene['support'].astype(np.uint8), (640,480), interpolation=cv2.INTER_NEAREST_EXACT)>0
    base, region, fit = plate_log_shadow(photo, mask, donors, rgb=True)
    assert abs(fit['region_delta_l1'] - rec['optics']['receiver']['region_delta_l1']) < 1.e-8
    # Use the archived source-light parameters with exactly the native sampler and shadow blur.
    rad = rec['radiance']
    lights = np.array(rad['incoming_mean']) + gaussian_directions()*rad['spread']
    assert lights.shape == (rad['emitters'], 2)
    v = (mesh['vertices_source']-origin)@axes/W
    a = shadow_fraction(recv, v, mesh['faces'], v, mesh['faces'][:0], lights)
    soft = cv2.GaussianBlur(a, (0,0), 1.45)
    soft += smooth((.5-soft)/.5) * (cv2.GaussianBlur(a, (0,0), 3.75) - soft)
    cam = dict(high=photo, target=mask, W=W, origin=origin, axes=axes, region=region, clean=base,
               shadow_gain=rad['max_log_attenuation'], old_visibility=soft, psf=rec['optics']['psf_px'])
    stats = support(cam, state)
    frozen = rad['surfaces']['source']
    for k in ['donors', 'tone', 'relative_height', 'plate', 'delta_l1', 'coating']:
        assert np.allclose(stats[k], frozen[k], rtol=0, atol=1.e-8), (key, k, stats[k], frozen[k])
    assert stats['patches'] == frozen['patches'] and stats['texture'] == frozen['texture']
    assert np.array_equal(cam['clean'][~region], photo[~region])
    # The last existing rendered control is a reference for visual inspection only.
    with np.load(old / 'control.npz', allow_pickle=False) as ctl:
        assert np.array_equal(ctl['labels'][0], mask) and not ctl['labels'][-1, mask].any()
        delta = ctl['xor']
        assert delta.shape == (65,480,640,3) and delta.dtype == np.uint8 and np.array_equal(delta[0],photo)
        last = np.bitwise_xor.reduce(delta, axis=0)
    bbox = tile([photo, cam['clean'], last], mask, ['原照片', '原底图 · 未加动态影子', '原 ray1 叉取 · f64'], folder/(key+'.png'))
    values = {k:cam[k] for k in ('high','target','W','origin','axes','region','clean','shadow_gain','old_visibility','psf')}
    values.update(plate_donors=donors, **state)
    archive = folder / (key+'.npz')
    write_npz(archive, values)
    return dict(key=key, source=rec['request'], archive=sha(archive), control=rec['control_sha256'],
                old_receiver=stats, reference_crop_xywh=bbox, selected=int(mask.sum()), region=int(region.sum()))


def run(folder, task):
    assert __debug__ and cv2.getNumThreads() == 1 and not cv2.ocl.useOpenCL()
    folder.mkdir(parents=True)
    # Numba adds a package digest and a temporary suffix beyond the Windows path limit.
    cache = str((folder/'numba').resolve())
    os.environ['NUMBA_CACHE_DIR'] = '\\\\?\\' + cache if os.name == 'nt' else cache
    stamp = dict(utc=datetime.now(timezone.utc).isoformat(), script=sha(Path(__file__)), cases=[r['key'] for r in cases()])
    save(folder/'start.json', stamp)
    try:
        rows = {}
        for x in cases():
            key = x['key']
            rows[key] = task(x, folder)
            save(folder/(key+'.json'),rows[key])
            print(key, rows[key]['archive'], flush=True)
        save(folder/'summary.json', dict(stamp=stamp, cases=rows))
    except Exception:
        save(folder/'failure.json', dict(traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    tag = parser.parse_args().tag
    assert tag.isalnum()
    run(BED/tag, reconstruct)

