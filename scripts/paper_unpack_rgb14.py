"""Read archived photo/plan pairs without a browser, GPU, Qt or vendor SDK.
The input is the exact RGB byte clip *before* each model's input transform.
"""
from pathlib import Path
from hashlib import sha256
import base64,json,sys,zlib,io
import numpy as np

HERE=Path(__file__).resolve().parent
META=json.loads((HERE/'manifest.json').read_bytes())
assert __debug__ and len(META['entries'])==13
def read_plan(name):
    rec=META['entries'][name]
    text=(HERE/rec['file']).read_bytes()
    assert rec['file']==name+'.js' and sha256(text).hexdigest()==rec['js_sha256']
    prefix=b'document.currentScript.plan='
    line,=text.splitlines()
    assert line.startswith(prefix) and line.endswith(b';')
    data=json.loads(line[len(prefix):-1])
    assert data['key']==name and data['sha256']==rec['sha256'] and data['arm']==rec['arm']
    plain=zlib.decompress(base64.b64decode(data['raw'],validate=True),wbits=-15)
    x=np.load(io.BytesIO(plain),allow_pickle=False)
    assert x.shape==(65,480,640,3) and x.dtype==np.uint8
    y=np.bitwise_xor.accumulate(x,axis=0)
    assert [sha256(frame).hexdigest() for frame in y]==data['rgb']==rec['rgb']
    delta=float(np.abs(y[1:].astype(np.int16)-y[0]).mean())
    assert delta>0 and abs(delta-rec['delta'])<1.e-9
    return y

if __name__=='__main__':
    assert len(sys.argv) in (1,3),'Run without arguments for a check, or give a key and a new filename ending in .npy'
    if len(sys.argv)==1:
        for k in META['entries']:
            clip=read_plan(k)
            print(k,clip.shape,clip.dtype,round(META['entries'][k]['delta'],4),flush=True)
        print('Verified all 845 input frames across 13 conditioning videos.')
    else:
        key,dest=sys.argv[1:]
        result=read_plan(key)
        assert dest.endswith('.npy')
        with Path(dest).open('xb') as f:
            np.save(f,result,allow_pickle=False)
        print(key,dest,result.shape,'uint8 RGB, THWC')
