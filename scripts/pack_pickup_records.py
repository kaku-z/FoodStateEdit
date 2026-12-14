"""Freeze a research supplement for the angular and timing experiments on six + two development photos."""
from zipfile import ZipFile, ZIP_DEFLATED
from pickup_atlas import ROOT,DOC,D,OUT,SCRIPTS,digest,read,Path,sys,json
import re
from hashlib import sha256

PRIMARY='grid1 cross/equilibrium4 ray1 beat2 beat3 clock_transfer2 jaw_ray1 seat_ray1 relief1 relief_contact1 ambient_control1 carry_forks1 carry_support1 coupled1 pinch_approach pinch_floor1 force_grip/motion_b seating_force/r3 sam_fresh1 sam_pair1 sam_coverage1 sam_carry1 glint_steel1 band_a skewer_view1 click/grid click/inputs three_clicks'.split()
RECORDS='''adaptive1 balance beat1 beat_components bed bed_shift1 click clock_bound1 clock_transfer1 com_margin continuous1
cross dev_extra entry_repair flux force_extra force_grip hidden1 limit_check new_geometry new_jaws new_seats overhang parts
parts_seams ray_click1 response_back response_receiver rhythm scene_changes seating_force source_return surface_trace tip_patch
track_residual view1 view2 visible_contrast angle_effects timing_plot relief_decoded relief_geometry ambient_edges ambient11 ambient_report1 carry_contrast carry_rhythm carry_return carry_gallery carry_counts2
sam_edge1 sam_to_lift sam_offsets1 sam_model1 glint_audit1 glint_audit2 glint_audit3 glint_probe1 glint_probe2 glint_probe3 glint_ltx1
skewer_audit1 skewer_check1 skewer_rank1 skewer_ltx1 band_measures selection_ltx1 floor_ltx1'''.split()
RUNS='''ltx_transfer ltx_click ltx_extra ltx_ray ltx_force ltx_coupled ltx_shell ltx_extended ltx_ext_turn ltx_recovered
ltx_beat ltx_bound ltx_view ltx_extra_fix ltx_receiver ltx_clock_spoon ltx_clock_food vace_ray ltx_relief ltx_pinch_b ltx_pinch_c ltx_ambient ltx_carry vace_seat vace_ambient vace_carry
ltx_switch ltx_sam ltx_sam_carry ltx_band ltx_glint ltx_floor ltx_jaws ltx_skewer'''.split()


def package(name):
    frozen=read(D/'grid1/protocol.json')['hashes']
    assert len(frozen)==149 and all(digest(ROOT/p)==v for p,v in frozen.items())
    entries={ROOT/p for p in frozen}
    entries.update(SCRIPTS/x for x in read(SCRIPTS/'pickup_study_files.json'))
    entries.update([SCRIPTS/'pickup_study_files.json',Path(__file__).resolve()])
    with ZipFile(D/'sam_scene.zip') as scene:
        for path in scene.namelist():
            if path.startswith(('foodstateedit/','scripts/')):
                assert digest(ROOT/path)==sha256(scene.read(path)).hexdigest(),path
                entries.add(ROOT/path)
        extras={p:scene.read(p) for p in ('requirements.txt','clock.json')}
    extras['README.md']=(D/'research_archive.md').read_bytes()
    entries.update(p for p in (D/'three_clicks/show').rglob('*') if p.suffix in ('.jpg','.html','.mp4','.js'))
    entries.add(D/'three_clicks/turn/compare.jpg')
    for ui in ('ray_lab','pickup_gallery','transfer_gallery'):
        entries.update(p for p in (SCRIPTS/ui).iterdir() if p.suffix in {'.css','.js','.html'})
    entries.update(DOC.glob('*_20261213.md'))
    entries.update(DOC.glob('*_20261214.md'))
    entries.add(D/'ambient_admission.json')
    for loc in ('click_inputs','click_observations','sam_repeat','switch_inputs','switch_observation'):
        assert (OUT/loc).is_dir()
        entries.update(p for p in (OUT/loc).iterdir() if p.suffix in ('.png','.npz','.json'))
    entries.update(OUT/n for n in ['switch_observation.log','click_observations.log','sam_repeat_points.json','sam_repeat.log','seq_all/clips.csv','seq_wrist/clips.csv'])
    for loc in ('click/measurements','sam_pair1/measurements','sam_fresh1','three_clicks'):
        entries.update((D/loc).rglob('*.png'))
        entries.update((D/loc).rglob('camera.npz'))
    entries.update(D/p for p in ('sam_pair1/control.jpg','sam_edge1/appearance.jpg','sam_coverage1/regions.png','sam_model1/contact.jpg'))
    for p in D.glob('*.txt'):
        if p.name.startswith(('sam_','band_','switch_','three_','bundle_publish_','counts1.','counts2.','bundle_carry','bundle_parts_latest')):
            entries.add(p)
    for d in ['sam_pair1','glint_probe3','glint_audit3','skewer_view1','pinch_floor1/comparison']:
        entries.update((D/d).rglob('*.png'))
    for group in PRIMARY+RECORDS:
        d=D/group
        assert d.is_dir(),d
        exts={'.json','.csv','.log'}
        if group in PRIMARY:
            exts.add('.npz')
        entries.update(p for p in d.rglob('*') if p.suffix in exts)
    entries.update((D/x) for x in ['click_key.json','observations.json','summary_notes.json','ray_notes_ltx.json','ray_notes_vace.json'])
    for group in ['dev_extra/inputs','click/inputs','dev_extra/ray1','entry_repair/ray1','entry_repair/r1','dev_extra/grid']:
        entries.update((D/group).rglob('*.npz'))
    for group in RUNS:
        assert (OUT/group/'finished.json').is_file(),group
        for folder in [group,group+'_input']:
            entries.update((OUT/folder).rglob('*.json'))
        entries.update((OUT/group).rglob('raw.mp4'))
        entries.update(OUT.glob(group+'*.log'))
    for sub in ['a100/panel24','a100/panel_surface24','a100/roll24','a100/roll_surface24','seq_all','seq_wrist','shadow_extended','align_final']:
        assert (OUT/sub).is_dir()
        entries.update((OUT/sub).rglob('*.json'))
        entries.update((OUT/sub).rglob('raw.mp4'))
    entries.update(OUT/x for x in ['vace_ray.log','vace_ray.cool.log','a100_gloss.log','a100_gloss.cool.log'])
    for sub in ['timing_plot/clock.svg','beat_components/timing.png','rhythm/chart_a/rhythm.png','scene_changes/r2/trajectories.png','scene_changes/r2/scene_changes.png']:
        entries.add(D/sub)
    for p in sorted(entries):
        assert p.is_file() and p.resolve().is_relative_to(ROOT) and not p.is_symlink(),p
        assert 'run_helpers' not in p.name
        if p.suffix not in {'.npz','.mp4','.png'}:
            assert re.search(rb'(?i)(?:-----BEGIN [a-z0-9 ._-]*PRIVATE KEY-----|hf_[a-z0-9]{30,}|ghp_[a-z0-9]{25,}|Authorization:\s*Bearer\s+\S{16,})',p.read_bytes()) is None,p
    table={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(entries)}
    assert set(table).isdisjoint(extras)
    table.update({name:sha256(data).hexdigest() for name,data in extras.items()})
    dest=D/name
    assert dest.parent==D and dest.suffix=='.zip'
    with ZipFile(dest,'x',ZIP_DEFLATED,compresslevel=3) as f:
        for p in sorted(entries):
            f.write(p,p.relative_to(ROOT).as_posix())
        for path,data in extras.items():
            f.writestr(path,data)
        f.writestr('manifest.json',json.dumps(table,indent=2))
    with ZipFile(dest) as f:
        assert f.testzip() is None and len(f.filelist)==len(table)+1
    print(dest,len(table),dest.stat().st_size,digest(dest))


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    package(sys.argv[1])
