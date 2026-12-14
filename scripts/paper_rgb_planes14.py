"""Deliver the frozen RGB plans for figure inspection from a local browser.
Only conditioning tensors pass through this code. All model outputs stay separate.
"""
from pathlib import Path
import base64,json,struct,sys,zipfile,zlib,shutil
from paper_crossmodel14 import P,ROOT,sha,sha256,read,template,photos,FIXED_ORDER,np

def package(d):
    d.mkdir()
    shutil.copyfile(Path(__file__).with_name('paper_unpack_rgb14.py'),d/'read_plan.py')
    lock=P/'p14v/protocol.json'
    assert sha(lock)=='3fc97b8bbd8b6d330ec5cd4e911e13daede1dba517c01701a82de13c729d8e93'
    assets=read(lock)['assets']
    rows=read(P/'disk_audit.json')['cases']
    records={}
    source=photos()
    intro=b"\x93NUMPY\x01\x00v\x00{'descr': '|u1', 'fortran_order': False, 'shape': (65, 480, 640, 3), }"
    for (key,arm),q in template().items():
        if arm in ('image','locate'):
            assert not q['control']
            continue
        assert arm in ('full','locate3d') and key in FIXED_ORDER and key not in records
        asset=assets[q['photo_path']+'|'+q['control']]
        src=ROOT/asset['control_path']
        assert sha(src)==asset['control_sha256']
        with zipfile.ZipFile(src) as arc:
            member=arc.getinfo('xor.npy')
            assert member.compress_type==zipfile.ZIP_DEFLATED and member.header_offset==0
            assert member.file_size==65*640*480*3+128
        raw=src.read_bytes()
        h=30+sum(struct.unpack_from('<HH',raw,26))
        body=raw[h:h+member.compress_size]
        plain=zlib.decompress(body,wbits=-15)
        assert len(plain)==member.file_size and plain.startswith(intro)
        assert zlib.crc32(plain)==member.CRC
        diffs=np.frombuffer(plain,np.uint8,offset=128).reshape(65,480,640,3)
        video=np.bitwise_xor.accumulate(diffs,axis=0)
        assert np.array_equal(video[0],source[rows[key]['photo']])
        delta=np.abs(video[1:].astype(np.int16)-video[0]).mean()
        assert delta>0 and abs(delta-asset['delta_l1'])<1e-9
        digests=[sha256(frame.tobytes()).hexdigest() for frame in video]
        assert digests[0]==asset['rgb0']
        header=dict(key=key,arm=arm,rgb=digests,sha256=asset['control_sha256'])
        envelope=json.dumps(dict(**header,raw=base64.b64encode(body).decode('ascii')),separators=(',',':'))
        path=d/(key+'.js')
        with path.open('x',encoding='ascii') as out:
            out.write('document.currentScript.plan='+envelope+';\n')
        records[key]=dict(**header,file=path.name,js_sha256=sha(path),delta=delta)
        print(key,member.compress_size,round(delta,3),flush=True)
    assert set(records)==set(FIXED_ORDER)
    with (d/'manifest.json').open('x') as f:
        json.dump(dict(source='Frozen 65 x 480 x 640 x 3 RGB byte plan before backend resizing and encoding.',
                       protocol=sha(lock),entries=records),f,indent=1,allow_nan=False)

if __name__=='__main__':
    assert __debug__ and sys.argv[1].isalnum() and Path.cwd().resolve()==ROOT
    package(P/sys.argv[1]/'conditions')
