"""Offline grasp search from a calibrated scene followed by a separate strict motion test."""
import argparse
from pathlib import Path
import os
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
T = ROOT/'outputs/pickup_transfer_20261213/force_grip'
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(ROOT))
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS',
                'NUMEXPR_NUM_THREADS','OPENCV_FOR_THREADS_NUM'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['NUMBA_CACHE_DIR'] = str(T/'numba')

from run_joint_pickup import prepare, calibrated_scene, load_preview, save, cv2, np
from prepare_projected_pickup import sha, read
from force_geometry import Domain
from force_optimizer import optimize
from force_balance import H, MU, BUDGET


def prepare_case(src, version):
    assert version.isidentifier()
    folder = T/version/(src.name+'_chopsticks')
    keys,x,scene,target = prepare(src,'chopsticks',folder)
    cam = calibrated_scene(scene, dict(target=target),x['photo'],x['support'])
    assert np.array_equal(cam['target'],x['target'])
    distance = cv2.resize(x['distance'],(640,480))*5/3
    assert distance.shape==cam['target'].shape and np.isfinite(distance).all()
    preview = load_preview(cam,distance)
    assert preview.shape==(33,4,4) and np.allclose(preview[:16],np.eye(4))
    cam['tr'] = dict(material_poses_camera=preview)
    np.save(folder/'nominal_load.npy',preview)
    return folder,keys,x,Domain(cam,scene),distance


def provenance():
    return {name:sha(ROOT/'scripts'/name) for name in
            ('force_geometry.py','force_balance.py','force_optimizer.py','com_margin.py')}


def run(src, version, proposals):
    folder,keys,x,domain,distance = prepare_case(src,version)
    print('scene prepared, samples',len(domain.cloud),'neighbours',len(domain.Q),flush=True)
    if proposals is None:
        rows = optimize(domain,folder,level=17,rounds=4)
        save(folder/'search.json',dict(inputs=keys,source=provenance(),budget_mg=BUDGET,mu=MU,h_W=H,
             archive_sha256=sha(folder/'ranked.json'),ranked=len(rows),level=17,rounds=4,
             static_pass=sum('radius_W' in k for k in rows),elapsed_s=perf_counter()-domain.start))
        return
    from force_motion import execute
    assert proposals.isidentifier()
    search = T/proposals/folder.name
    meta = read(search/'search.json')
    assert meta['inputs']==keys and meta['source']==provenance()
    assert meta['archive_sha256']==sha(search/'ranked.json')
    assert (meta['mu'],meta['h_W'],meta['budget_mg'])==(MU,H,BUDGET)
    rows = read(search/'ranked.json')
    assert len(rows)==meta['ranked']>0
    save(folder/'geometry_source.json',dict(proposals=proposals,search=meta))
    execute(folder,keys,x,domain,distance,rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('version')
    parser.add_argument('--proposals',help='newly generated, same-scene geometry search version')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.src,args.version,args.proposals)

