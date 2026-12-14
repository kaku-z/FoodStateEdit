"""One fixed fork example plus full development-set geometry for the method figure."""
from paper_effects14 import *
from PIL import Image
from math import degrees

def extract(dest):
    src=P/'pose'
    manifest=read(src/'manifest.json')
    assert manifest['complete_blocks']==10 and len(manifest['cells'])==40
    dest.mkdir(parents=True)
    records={};preview=[]
    for k in ACTIONS:
        r=read(ROOT/'outputs/pickup_transfer_20261213/coupled1'/k/'complete.json')
        d=Path(r['parent']['reference'])
        assert d.is_relative_to(ROOT)
        frontier=read(d/'frontier.json')
        eta=frontier['eta']
        assert abs(eta-r['rotation_eta'])<1.e-10 and abs(frontier['gain']-frontier['retained'])<1.e-8
        assert np.array_equal(frontier['knots'],np.arange(17)/16)
        u=np.array(frontier['utilities'])
        assert u.shape==(17,2) and (np.diff(u[:,0])>=0).all() and (np.diff(u[:,1])<=0).all()
        cells={a['arm']:a for a in manifest['cells'] if a['key']==k}
        clocks={}
        for arm,meta in cells.items():
            folder=ROOT/meta['from_dir']
            assert sha(folder/'complete.json')==meta['complete_sha256']
            assert sha(folder/'control.npz')==meta['control_sha256']
            assert sha(folder/'motion.npz')==meta['pose_sha256']
            data=read(folder/'clock.json')
            assert data['frames']==list(range(28,65)) and data['phase_sha256']==meta['bound_phase_sha256']
            clocks[arm]=data['phase']
        assert clocks['a0t0']==clocks['a1t0'] and clocks['a0t1']==clocks['a1t1']
        assert abs(degrees(np.linalg.norm(data['fit_theta_rad']))-cells['a1t1']['angle_deg'])<1.e-7
        a=cells['a1t1']['angle_deg']
        values=dict(key=k,eta=eta,balance=frontier['gain'],angle_deg=a,limit_deg=a/eta)
        for stage in ['old','balanced','ray']:
            values['uncertainty_'+stage],values['relief_'+stage]=frontier[stage]
        preview.append(values)
        records[k]=dict(**values,fitted=clocks['a1t1'],nominal=clocks['a0t0'],frames=data['frames'],
                     knots=frontier['knots'],utility=frontier['utilities'],frontier=sha(d/'frontier.json'))
    k='broccoli_fork'
    clips={r['task']['arm']:r for r in collect(['p14a'])
           if r['task']['key']==k and r['task']['model']=='ltx' and r['task']['seed']==11}
    assert set(clips)=={'a0t0','a0t1','a1t0'}
    assert len({r['task']['prompt'] for r in clips.values()})==1
    frames=[]
    for arm,r in clips.items():
        path=ROOT/r['raw']
        assert sha(path)==r['sha']
        frameset=decode(path,'ltx',False)
        for f,box in [(39,[280,230,430,380]),(64,[410,210,560,360])]:
            if (arm,f) in [('a1t0',39),('a0t1',64)]: continue
            coords=np.array(box)*6
            assert (coords%5==0).all()
            name=f'{arm}_{f}.png'
            im=Image.fromarray(frameset[f]).crop(tuple((coords//5).tolist()))
            assert im.size==(180,180)
            im.save(dest/name)
            frames.append(dict(example=k,frame=f,arm=arm,box_640=box,raw=r['sha'],crop=name,digest=sha(dest/name)))
    assert len(frames)==4
    dumpcsv(dest/'angle.csv',preview)
    save(dest/'method_graph.json',dict(inputs=records,manifest=sha(src/'manifest.json'),script=sha(Path(__file__)),
                  frames=frames,table=sha(dest/'angle.csv')))

if __name__=='__main__':
    _,tag=sys.argv
    assert tag.isalnum()
    cv2.setNumThreads(1)
    extract(P/'article/assets'/tag)
