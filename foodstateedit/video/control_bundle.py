"""Portable action/geometry/evidence bundle; contains no video-model weights.

Adapters translate this contract into a model's native inputs. Successful
export is not evidence that a particular generator follows the constraints.
"""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .evidence_policy import reference_strength


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ControlBundle:
    def __init__(self, directory):
        self.root = Path(directory)
        self.info = json.loads((self.root / 'bundle.json').read_text(encoding='utf-8'))

    def image(self, name):
        return np.asarray(Image.open(self.root / name).convert('RGB'))

    def array(self, name):
        return dict(np.load(self.root / name, allow_pickle=False))

    def scene(self):
        """One entity and trajectory for every renderer and backend adapter."""
        return (self.info['render_meta'], self.array('entity.npz'),
                self.array('utensil.npz'), self.array('utensil_bind.npz'),
                self.array('source_state.npz'), self.array('trajectory.npz'),
                self.info['geometry_info'])


def refresh_target_evidence(bundle, *, preserve_confidence=False):
    """Reproject evidence ownership after changing an action's target pose."""
    from .scene_space import canvas_field
    root, meta = bundle.root, bundle.info['render_meta']
    exposure = canvas_field(np.asarray(Image.open(root/'source_cavity.png').convert('L')), meta)
    exposure = np.clip(exposure.astype(np.float32)/255, 0, 1)
    mask = lambda name: np.asarray(Image.open(root/(name+'_mask.png')).convert('L'), np.float32)/255
    food, tool, observed, inferred = [mask(n) for n in ['food', 'tool', 'observed', 'inferred']]
    visible = exposure*(1-np.clip(food+tool, 0, 1))
    confidence, _ = reference_strength(observed, inferred, inferred>.01, tool>.01, food>=.01)
    confidence = confidence*(1-visible) + .35*visible
    for name, image in [('source_mask', exposure), ('visible_exposure_mask', visible),
                        ('appearance_confidence', confidence)]:
        if name=='appearance_confidence' and preserve_confidence:continue
        Image.fromarray(np.uint8(np.rint(image*255))).save(root/(name+'.png'))


def export_bundle(experiment, key, destination):
    """Export a completed continuous-entity case without changing its geometry."""
    from .scene_space import canvas_field
    root, out = Path(experiment), Path(destination)
    prepared, plan = root / 'prepared' / key, root / 'plans' / key
    meta = json.loads((root/'snapshot/prepared'/key/'preparation.json').read_text())
    condition = json.loads((prepared/'condition.json').read_text())
    report = json.loads((prepared/'mesh_report.json').read_text())
    geometry = json.loads((plan/'plan.json').read_text())
    out.mkdir(parents=True, exist_ok=False)
    assets = {
        **{n: prepared/n for n in ['first.png', 'last_reference.png', 'layout.mp4',
                                   'food_mask.png', 'tool_mask.png',
                                   'observed_mask.png', 'inferred_mask.png',
                                   'trajectory.npz', 'mesh_report.json']},
        'entity.npz': plan/'payload.npz', 'source_state.npz': plan/'source_state.npz',
        'utensil.npz': plan/'utensil_carry.npz', 'utensil_bind.npz': plan/'trajectory.npz',
        'source_before.png': Path(meta['geometry'])/'source.png',
        'source_after.png': plan/'conserved_proxy.png', 'source_cavity.png': plan/'cavity_mask.png',
    }
    for name, path in assets.items():
        shutil.copy2(path, out/name)
    tr = dict(np.load(out/'trajectory.npz'))
    n = len(tr['poses_camera'])
    attached = np.flatnonzero(tr['load_attached'])
    detach = int(attached[0]) if len(attached) else n
    exposure = canvas_field(np.asarray(Image.open(out/'source_cavity.png').convert('L')), meta)
    exposure = np.clip(exposure.astype(np.float32)/255, 0, 1)
    read_mask = lambda name: np.asarray(Image.open(out/(name+'_mask.png')).convert('L'), np.float32)/255
    food, tool, observed, inferred = [read_mask(k) for k in ['food', 'tool', 'observed', 'inferred']]
    visible_exposure = exposure * (1-np.clip(food+tool, 0, 1))
    confidence, _ = reference_strength(observed, inferred, inferred>.01, tool>.01, food>=.01)
    # The cavity's RGB is inferred even when its shape is explicitly planned.
    # It must not silently become a photographic texture anchor.
    confidence = confidence*(1-visible_exposure) + .35*visible_exposure
    Image.fromarray(np.uint8(np.rint(exposure*255))).save(out/'source_mask.png')
    Image.fromarray(np.uint8(np.rint(visible_exposure*255))).save(out/'visible_exposure_mask.png')
    Image.fromarray(np.uint8(np.rint(confidence*255))).save(out/'appearance_confidence.png')
    info = dict(schema='foodstateedit.control_bundle.v1', id=key, frames=n,
                fps=condition['fps'], size=condition['size'], prompt=condition['prompt'],
                default_seed=condition.get('seed', 11), source_transition_frame=detach,
                render_meta=dict(utensil=meta['utensil'], size=meta['size'],
                                 renderer={k:meta['renderer'][k] for k in ['crop', 'size']}),
                geometry_info={k:geometry[k] for k in ['plate_width', 'action_scale'] if k in geometry},
                entity_sha256=report['entity_sha256'],
                relative_source_load_gap=report['relative_source_load_gap'],
                evidence=dict(observed_photo=1., inferred_surface=.35, bare_utensil=.10,
                              inferred_source_exposure=.35, confidence_is_probability=False),
                coordinates='camera coordinates; poses map source/canonical vertices to camera',
                mask_semantics='target-visible fractional coverage; 0=absent, 255=full coverage',
                limitations=['Single-image thickness, hidden material and cavity texture remain inferred',
                             'Geometry conservation does not guarantee RGB-output conservation',
                             'A model adapter cannot add controls unsupported by the generator'])
    info['asset_sha256'] = {p.name:sha(p) for p in out.iterdir() if p.is_file()}
    write_json(out/'bundle.json', info)
    return ControlBundle(out)


def prepare_ltx(bundle, destination):
    """Thin adapter to the installed LTX endpoint/IC-LoRA interface."""
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    names = ['first.png', 'last_reference.png', 'layout.mp4', 'trajectory.npz',
             'food_mask.png', 'tool_mask.png', 'observed_mask.png', 'inferred_mask.png']
    names += [n for n in ['appearance_confidence.png','appearance_region.png'] if (bundle.root/n).exists()]
    for name in names:
        shutil.copy2(bundle.root/name, out/name)
    if (bundle.root/'surface_states').exists():
        shutil.copytree(bundle.root/'surface_states',out/'surface_states')
    # Include inferred source appearance in the same uncertainty policy as
    # hidden food surfaces. No source-side geometry or entity is modified.
    food_inferred = np.asarray(Image.open(out/'inferred_mask.png').convert('L'))
    exposure = np.asarray(Image.open(bundle.root/'visible_exposure_mask.png').convert('L'))
    Image.fromarray(np.maximum(food_inferred, exposure)).save(out/'inferred_mask.png')
    info = bundle.info
    write_json(out/'condition.json', dict(id=info['id'], group='G_contact',
        size=info['size'], prompt=info['prompt'], frames=info['frames'], fps=info['fps'],
        seed=info['default_seed'], bundle=str(bundle.root.resolve()),
        input_hashes={n:sha(out/n) for n in names}))
    write_json(out/'adapter.json', dict(backend='ltx25_ic_lora', entity_sha256=info['entity_sha256'],
        core_bundle_sha256=sha(bundle.root/'bundle.json'),
        uses=['layout video', 'endpoint references', 'pooled reference confidence'],
        source_exposure_rgb='inferred; now released with other inferred surfaces',
        guarantee='Input translation only; generator adherence requires actual inference'))
    return out


def prepare_vace(bundle, destination, *, guard=6, supersampling=2, control_mode='geometry'):
    """Thin adapter to run_first_bite_video.py's existing GeoEdit/VACE path.

    Wan's causal groups and known/generated masks live here, not in the core
    action representation. Gray mask fill is selected on the inference CLI.
    Large per-frame arrays are made only when this adapter is requested.
    """
    from scipy.ndimage import binary_dilation
    from .contour_render import clay_frames
    from .scene_space import canvas_field
    from .latent_aligned import align_generate, alignment_report, required_holds
    from .action_time import endpoint_time_map, sample_action
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    info = bundle.info
    meta, entity, tool, bind, state, trajectory, geometry = bundle.scene()
    n, (width, height) = info['frames'], info['size']
    start, end = required_holds(n)
    time_map = endpoint_time_map(n, start, end)
    trajectory = sample_action(trajectory, time_map)
    attached = np.flatnonzero(trajectory['load_attached'])
    detach = int(attached[0]) if len(attached) else n
    np.savez_compressed(out/'trajectory.npz', **trajectory)
    first, last = bundle.image('first.png'), bundle.image('last_reference.png')
    after = canvas_field(bundle.image('source_after.png'), meta)
    if control_mode=='photometric':
        from .surface_appearance import render_surface_state
        surface_before=bundle.image('source_before.png');surface_after=bundle.image('source_after.png')
        surface_edit=(np.asarray(Image.open(bundle.root/'appearance_edit_mask.png').convert('L'))>0
                      if (bundle.root/'appearance_edit_mask.png').exists() else state['continuous_coverage']>.02)
    source = np.asarray(Image.open(bundle.root/'source_mask.png').convert('L'))>0
    appearance_source=source.copy()
    if (bundle.root/'appearance_edit_mask.png').exists():
        edited=np.asarray(Image.open(bundle.root/'appearance_edit_mask.png').convert('L'))
        appearance_source |= canvas_field(edited,meta)>0
    known = np.empty((n, height, width, 3), np.uint8)
    control = np.empty_like(known)
    generate = np.zeros((n, height, width), bool)
    occlusion = np.zeros_like(generate)
    for frame, fields in clay_frames(meta, entity, tool, bind, state, trajectory,
                                    geometry, supersampling=supersampling, layers=True):
        control[frame] = fields['control']
        if control_mode=='photometric':
            control[frame]=render_surface_state(meta,entity,tool,bind,state,trajectory,geometry,
                surface_before,surface_after,None,frame=frame,edit_mask=surface_edit,supersampling=supersampling)
        food_visible, tool_visible = fields['food']>0, fields['tool']>0
        food_moved = not np.allclose(trajectory['material_poses_camera'][frame],
                                     trajectory['material_poses_camera'][0], atol=1e-10, rtol=0)
        moving = tool_visible | (food_visible if food_moved else False)
        occlusion[frame] = tool_visible | (food_visible if food_moved else False)
        known[frame] = after if food_moved or frame >= detach else first
        editable = moving.copy()
        if food_moved or frame >= detach:
            editable |= appearance_source  # appearance edit domain is not the removed volume
        if abs(frame-detach)<=2:
            editable |= source
        generate[frame] = binary_dilation(editable, iterations=guard) if guard else editable
    known[:start] = first
    known[-end:] = last
    generate[:start] = False
    generate[-end:] = False
    aligned = align_generate(generate)
    report = alignment_report(generate, aligned)
    np.savez_compressed(out/'conditions.npz', known=known, control=control,
        generate=generate, generate_model=aligned, occlusion=occlusion,
        source_mask=source, source_appearance_mask=appearance_source,
        first=first, last=last, source_after=after)
    write_json(out/'preparation.json', dict(id=info['id'], fps=info['fps'],
        video_prompt=info['prompt'], schedule=dict(n_frames=n,
        source_transition_frame=detach), bundle=str(bundle.root.resolve())))
    write_json(out/'adapter.json', dict(backend='geoedit_vace', control_mode=control_mode,entity_sha256=info['entity_sha256'],
        core_bundle_sha256=sha(bundle.root/'bundle.json'), temporal_alignment=report,
        endpoint_holds=[start,end], recommended_mask_fill='gray',
        source_frame_times=time_map.tolist(), source_transition_frame=detach,
        time_conversion='Explicit stationary endpoint holds; interpolate tool + local grasp; same entity and ordered action',
        source_exposure_rgb='editable because inferred; controlled by the shared geometric video',
        uses=['same entity and poses', 'coverage-AA control', 'known/generated masks', 'TTM control video'],
        not_supported=['LTX endpoint-token confidence has no identical VACE API'],
        guarantee='Input translation only; no generator quality or conservation guarantee'))
    return out
