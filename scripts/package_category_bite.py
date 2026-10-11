"""Package category inputs, observations and the small executable code closure."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


SCRIPTS='''bite_camera_response build_whole_bite_lift category_bite_policy
complete_whole_bite_plate compose_whole_bite_layers mld2_real_geometry_v2
mld2_real_spoon_v3 observe_category_bite photographic_bite_render
prepare_category_bite_data prepare_category_bite_inputs prepare_whole_bite_condition
probe_mld3_metal_conditioning refine_whole_bite_lift rigid_bite_pose
run_category_bite_batch run_category_bite run_mld4_lama_source run_paired_exposure_a0
show_category_bite_results show_category_bite_visual spoon_reflection_prior
category_bite_detail finish_category_materials sync_category_bite_results
category_scene_response observe_sausage_family rescue_sausage_observations
merge_category_observations category_food_surface category_observed_surface category_empty_spoon
sync_category_layers show_category_batch_contact category_source_exposure category_joint_harmonize show_category_joint_comparison'''.split()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();repo=Path(__file__).resolve().parents[1];bundle=root/'gpu_bundle'
    (bundle/'code/scripts').mkdir(parents=True,exist_ok=True)
    for name in SCRIPTS:shutil.copy2(repo/'scripts'/f'{name}.py',bundle/'code/scripts'/f'{name}.py')
    for f in (repo/'foodstateedit').rglob('*.py'):
        dest=bundle/'code'/f.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    for tree in ['inputs','context']:shutil.copytree(root/tree,bundle/tree,dirs_exist_ok=True)
    for name in ['manifest.json','policy.json','experiment_notes.json','selection_changes.json','visual_acceptance.json']:
        if (root/name).exists():shutil.copy2(root/name,bundle/name)
    (bundle/'RUN.txt').write_text('''CATEGORY BITE - SHARED VISUAL DEVELOPMENT PIPELINE

One real RGB input and one category policy. No image-ID coordinate table,
per-picture parameter choice, manually selected output seed, or after-photo.
Scope: whole sausage portions or automatically selected edge bites on a visible plate.
All 21 development photographs are retained, including weak semantic observations.
Two fixed material-generation seeds (11,23) are displayed for each selected input.
All photographs have now been viewed; this is NOT a held-out quality benchmark.

Geometry: SAM3 input observations, MoGe camera/depth, shared closed food proxy,
plate-plane fit, robust convex visible-surface fit, explicit food-spoon seating
and shared left/right oblique pose candidates. The full bowl enters the margin objective.
When compact_cut is enabled, round patties admit quarter portions and exposed
boundaries admit spoon-sized round cuts; thin crescents are excluded by compactness.
Big-LaMa completes the source. Edge cuts expose a constructed plate core before
a second Big-LaMa pass blends its boundary and the old shadow.
If the removed item is supported by green food instead of visible plate,
the shared source_exposure branch continues the adjacent vegetable material.
Appearance: target-state depth and a food RGB reference, magnified 768px head crop,
flow-noised target latent, crop-edge taper, then steel colour/camera response.
Food radiance and empty steel radiance are generated separately when separate_surfaces
is enabled. A shared projected food mask assigns ownership to the final layers.
When harmonize is configured, a final joint pass uses the completed photographic
background and original food crop as native references. Food latent anchoring and
coarse RGB correction retain the bite while the steel and contact lighting adapt.
The source removal is preserved outside the foreground edit region. This is a
generative appearance refinement, not an exact final-pixel geometry guarantee.
See policy.json for the selected appearance-reference mode and diffusion settings.
No new model training; the hidden food surface is inferred, not measured.

Server runtimes and model locations are in code/scripts/run_category_bite.py.
GEO=/host/space0/guo-z/tf-ufi/food3d_pilot_20260928/venv/bin/python

NEW PHOTOGRAPHS:
$GEO code/scripts/prepare_category_bite_inputs.py --images /path/to/photos --output /path/to/new_run --policy policy.json
CUDA_VISIBLE_DEVICES=0 $GEO code/scripts/run_category_bite.py --root /path/to/new_run

REPLAY THE INCLUDED PHOTOGRAPHS WITH CACHED INPUT OBSERVATIONS:
$GEO code/scripts/run_category_bite_batch.py --root . --split all --gpus 0 1 2 3
$GEO code/scripts/show_category_bite_visual.py --root .

RESUME APPEARANCE ONLY AFTER BASE GEOMETRY/GENERATION:
$GEO code/scripts/run_category_bite_batch.py --root . --split all --gpus 0 1 2 3 --stages detail layers exposure harmonize

Weights are reused from gp40 and are not included. The package is a post-run
source snapshot, not a preregistered test-set freeze. Dataset: Nutrition5k,
CC BY 4.0, original image URLs and hashes in manifest.json. Execution coverage,
proxy contact and mask measurements are not independent visual-quality ratings.
''',encoding='utf-8')
    files={f.relative_to(bundle).as_posix():hashlib.sha256(f.read_bytes()).hexdigest()
        for f in bundle.rglob('*') if f.is_file() and f.name!='files.sha256.json'}
    (bundle/'files.sha256.json').write_text(json.dumps(files,indent=2))
    with tarfile.open(root/'gpu_bundle.tar.gz','w:gz') as archive:archive.add(bundle,arcname='gpu_bundle')
    print(json.dumps(dict(files=len(files),archive=str(root/'gpu_bundle.tar.gz'))))


if __name__=='__main__':main()
