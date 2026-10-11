"""Bundle the web app and precomputed examples, excluding user uploads and logs."""
from pathlib import Path
import json
import zipfile


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent
    reference = repo / 'outputs/category_bite_sausage_compact_v7_20261010'
    if not reference.is_dir():
        reference = repo / 'results/category_bite_sausage_compact_v7_20261010'
    output = repo / 'artifacts/first_bite_web_demo.zip'
    output.parent.mkdir(exist_ok=True)
    files = [p for p in here.rglob('*') if p.is_file() and p.suffix != '.log' and '__pycache__' not in p.parts]
    files += [reference / 'policy.json', reference / 'manifest.json']
    for row in json.loads((reference / 'manifest.json').read_text(encoding='utf-8'))['cases']:
        files.append(reference / row['input'])
        files += [reference / 'joint_final' / row['id'] / 'qwen_surface' /
                  ('sigma0.95_seed%d' % seed) / 'final.png' for seed in [11, 23]]
    evidence=repo/'outputs/material_transfer_20261011'
    if not evidence.is_dir():
        evidence=repo/'results/material_transfer_20261011'
    for pattern in ['index.html','summary.json','manifest.json','protocol.json','freeze_v2.json','freeze_release.json','freeze_speed_v6.json','speed_v6_report.json','freeze_algorithm_v7.json','algorithm_v7_report.json','algorithm_v7/index.html','algorithm_v7/*/*.png','algorithm_v7/*/*.jpg','algorithm_v7/*/*.json','execution_report.json','iteration_changes.json','inputs/*/before.png']:
        files += list(evidence.glob(pattern))
    for branch in ['', 'repairs_v2_1/', 'action_v3/', 'shape_v4/', 'pose_v5/']:
        for pattern in ['runs/*/context/*/selected.png','runs/*/cases/*/proxy.png','runs/*/joint_final/**/final.png']:
            files += list(evidence.glob(branch+pattern))
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(repo).as_posix())
    print(output)
    print(len(files), 'files;', round(output.stat().st_size / 1024**2, 2), 'MiB')


if __name__ == '__main__':
    main()
