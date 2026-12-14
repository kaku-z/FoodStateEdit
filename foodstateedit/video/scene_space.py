"""Camera/canvas and articulated-tool coordinates, independent of video models."""
import numpy as np
from PIL import Image

from foodstateedit.utensils.natural_motion import apply
from foodstateedit.utensils.geometry import chopsticks_mesh, ChopsticksSpec
from foodstateedit.utensils.articulated import pinch_mesh


def fit_canvas(rgb, size):
    width, height = size
    im = Image.fromarray(rgb)
    scale = min(width / im.width, height / im.height)
    fitted = (round(im.width * scale), round(im.height * scale))
    resized = np.asarray(im.resize(fitted, Image.Resampling.LANCZOS))
    x, y = (width - fitted[0]) // 2, (height - fitted[1]) // 2
    padding = [(y, height - fitted[1] - y), (x, width - fitted[0] - x)]
    padding += [(0, 0)] * (resized.ndim - 2)
    canvas = np.pad(resized, padding, mode='edge')
    return canvas, [x, y, x + fitted[0], y + fitted[1]]


def canonical_mesh(kind, tool, old, tr, width, frame):
    if kind in ('chopsticks', 'tongs') and bool(tr.get('asymmetric_grip', False)):
        return pinch_mesh(kind, float(tr['opening'][frame]) / width,
                          float(tr['closed_gap']) / width, scale=width,
                          jaw_half_height=float(tr.get('jaw_half_height', .017)))
    if kind == 'chopsticks':
        return chopsticks_mesh(tr['opening'][frame] / width + 2 * ChopsticksSpec().tip_radius,
                               scale=width)
    mesh = dict(tool)
    mesh['vertices'] = apply(np.linalg.inv(old['poses_camera'][-1]), tool['vertices'])
    return mesh


def projected_canvas(meta, intrinsics):
    if 'canvas_transform' in meta:
        return np.asarray(meta['canvas_transform']) @ intrinsics
    x0, y0, x1, y1 = meta['renderer']['crop']
    cw, ch = meta['renderer']['size']
    width, height = meta['size']
    scale = min(width / cw, height / ch)
    fw, fh = round(cw * scale), round(ch * scale)
    pad = ((width - fw) // 2, (height - fh) // 2)
    transform = np.array([[scale*cw/(x1-x0), 0, pad[0]-scale*cw*x0/(x1-x0)],
                          [0, scale*ch/(y1-y0), pad[1]-scale*ch*y0/(y1-y0)],
                          [0, 0, 1.]])
    return transform @ intrinsics


def scaled_meta(meta, size):
    """Scale the existing camera transform, retaining fractional padding.

    Re-fitting a tiny latent canvas would round the original image padding
    again and shift the correspondence by a substantial fraction of a token.
    """
    width,height=size
    scale=np.diag([width/meta['size'][0],height/meta['size'][1],1.])
    transform=scale @ projected_canvas(meta,np.eye(3))
    return dict(meta,size=[width,height],canvas_transform=transform.tolist())


def canvas_field(field, meta, nearest=False):
    x0, y0, x1, y1 = meta['renderer']['crop']
    size = tuple(meta['renderer']['size'])
    mode = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    im = np.asarray(Image.fromarray(field[y0:y1, x0:x1]).resize(size, mode))
    if not nearest:
        return fit_canvas(im, meta['size'])[0]
    width, height = meta['size']
    scale = min(width / size[0], height / size[1])
    fitted = (round(size[0] * scale), round(size[1] * scale))
    x, y = (width - fitted[0]) // 2, (height - fitted[1]) // 2
    values = np.asarray(Image.fromarray(im).resize(fitted, Image.Resampling.NEAREST))
    return np.pad(values, ((y, height - fitted[1] - y),
                           (x, width - fitted[0] - x)), mode='edge')
