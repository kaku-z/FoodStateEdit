"""Verify ready-to-package inputs against the development photograph and audited traces."""
import argparse
from hashlib import sha256
from skewer_core import ROOT, T, jobs, sha, read, save, load, Path, np, cv2
from skewer_solve import verify_files, check_group
from PIL import Image


def run(out,audits):
    inputs = read(out/'inputs.json')
    verify_files(inputs)
    checks = check_group(inputs['checks'])
    assert sha(checks/'solutions.json')==inputs['checks_sha256']
    audit = read(audits/'protocol.json')
    verify_files(audit)
    assert audit['group']==out.name and audit['summary_sha256']==sha(out/'summary.json')
    verify_files(read(out/'contrast_protocol.json'))
    summary=read(out/'summary.json')
    contrast=read(out/'contrast.json')
    manifest=read(audits/'summary.json')
    assert sha(out/'contrast_protocol.json')==contrast['protocol_sha256']
    first=ROOT/'outputs/pickup_contact_20261213/ltx_transfer_input'
    request=read(first/'protocol.json')
    compat=[]
    for job in jobs():
        key=job['key']
        folder=out/key
        solution=read(checks/key/'solution.json')
        rec=summary['results'][key]
        assert sha(checks/key/'solution.json')==rec['solution_sha256']
        assert sha(audits/key/'audit.json')==manifest['audits'][key]
        if rec['status']!='accepted':
            assert not folder.exists() and solution['selected'] is None and contrast['cases'][key]['measurement'] is None
            continue
        joint=read(folder/'complete.json')
        assert joint['request']==read(T/'coupled1'/key/'complete.json')['request']==read(Path(job['src'])/'identity.json')
        assert sha(folder/'complete.json')==rec['complete_sha256']
        assert sha(folder/'control.npz')==joint['control_sha256']
        assert sha(folder/'motion.npz')==joint['pose_sha256']
        assert joint['binding']['rigid_error']<1.e-8 and 0<=joint['relative_volume_error']<1.e-8 and joint['mean_delta_l1']>0
        assert joint['tool']=='fork' and joint['binding']['bind_frame']==28
        prior=read(T/'coupled1'/key/'complete.json')
        assert joint['receiver']==prior['receiver']
        q,=[m for m in request['cases'] if m['key']==key]
        image=first/key/'first.png'
        assert sha(image)==q['first_sha256']
        raw=load(folder/'control.npz')
        assert set(raw)=={'xor','labels'}
        rgb=np.bitwise_xor.accumulate(raw['xor'],axis=0)
        assert rgb.shape==(65,480,640,3) and rgb.dtype==np.uint8
        with Image.open(image) as ref:
            resized=cv2.resize(rgb[0],(768,576),interpolation=cv2.INTER_LANCZOS4)
            assert np.array_equal(resized,np.asarray(ref))
        key_sha=sha256(rgb[0].tobytes()).hexdigest()
        assert key_sha==contrast['cases'][key]['denominator']['raw_photo_sha256']
        selected=read(audits/key/'audit.json')['skewer']
        assert min(selected['cues']['late_min'])>=2 and min(selected['cues']['at_bind'])>=2
        assert selected['ingress']['non_tine_peak']==selected['ingress']['early_vertex_max']==0
        assert selected['columns65']['negative_samples']==0
        row=contrast['cases'][key]['late']
        print(key,'late',row['coupled1']['C'],row['skewer']['C'],row['coupled1']['J'],row['skewer']['J'],row['common_delta'],row['net_single'],row['sensitivity']['2'])
        compat.append(dict(spec=f'{out.name}/{key}:{key}',first_sha256=q['first_sha256'],
                           raw_photo_sha256=key_sha,control_sha256=joint['control_sha256'],motion_sha256=joint['pose_sha256']))
    assert len(compat)==sum(q['status']=='accepted' for q in summary['results'].values())
    save(out/'compatibility.json',dict(cases=compat,contrast_sha256=sha(out/'contrast.json'),
        audit_sha256=sha(audits/'summary.json'),checks_sha256=sha(checks/'solutions.json'),
        script_sha256=sha(Path(__file__)),photos_sha256=sha(first/'protocol.json')))
    print('verified',[r['spec'] for r in compat],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('controls')
    ap.add_argument('audit')
    args=ap.parse_args()
    run(check_group(args.controls),check_group(args.audit))
