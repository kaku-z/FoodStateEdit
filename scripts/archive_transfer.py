"""Archive the material needed to trace the six-photo tests; no copied model weights or unused data."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import sys
from benchmark_pickups import BASE,ROOT
from prepare_projected_pickup import OUT,read,sha

def freeze(tag,click):
    src=ROOT/'scripts'
    protocol=BASE/'grid1'/'protocol.json'
    entries=read(protocol)['hashes']
    files={ROOT/k for k in entries}
    assert all(sha(ROOT/k)==v for k,v in entries.items())
    files.update(ROOT/'docs'/s for s in ('PICKUP_TRANSFER_20261213.md','PICKUP_CONTACT_20261213.md','PICKUP_SPACE0_20261213.md'))
    files.update(src/f for f in (
        'build_transfer_gallery.py','build_transfer_report.py','transfer_movie.py','transfer_overview.py','transfer_stills.py',
        'prepare_transfer_ltx.py','run_transfer_ltx.py','prepare_followup_layouts.py','run_followup_layouts.py','export_layout_trials.py',
        'prepare_scene_clicks.py','observe_click_scene.py','click_space0.sh','decode_click_scene.py','run_click_probes.py',
        'measure_click_transfer.py','run_click_matrix.py','resolve_spoon.py','pressure_projection.py','archive_transfer.py',
        'pickup_space0.sh','run_pickup_ltx_gp36.sh','run_pickup_vace_gp36.sh'))
    for sub in ('pickup_gallery','transfer_gallery'):
        files.update(p for p in (src/sub).iterdir() if p.suffix in {'.html','.css','.js'})
    files.update([BASE/'click_key.json',BASE/'observations.json',BASE/'summary_notes.json',BASE/'cross'/'supplementary_support.json'])
    for folder in [BASE/'grid1',BASE/click,*(BASE/'cross'/f'equilibrium{i}' for i in (1,2,3,4))]:
        assert folder.is_dir()
        files.update(p for p in folder.rglob('*') if p.suffix in {'.log','.npz','.json','.py'})
    files.update(BASE.glob('cross_equilibrium*_*.txt'))
    for art in ('click_inputs','ltx_transfer_input','ltx_extra_input','ltx_transfer','ltx_extra'):
        assert (OUT/art).is_dir()
        files.update((OUT/art).rglob('*.json'))
    files.update([OUT/'ltx_transfer_input_preflight.log',OUT/'ltx_extra_input_preflight.log'])
    assert len(files)>170
    ordered=sorted(files)
    assert all(f.is_file() and f.resolve().is_relative_to(ROOT) and not f.is_symlink() for f in ordered)
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in ordered}
    archive=BASE/tag
    with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for k in hashes:
            z.write(ROOT/k,k)
        z.writestr('manifest.json',json.dumps(hashes,indent=2))
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.filelist)==len(hashes)+1
    print('Research records',len(hashes),archive.stat().st_size,sha(archive))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    freeze(sys.argv[1],sys.argv[2])
