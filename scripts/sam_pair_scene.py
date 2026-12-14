"""Freeze all camera and receiver inputs, change just the SAM3 candidate chosen at the same click."""
import sys
from prepare_projected_pickup import np,cv2,sha,save,read,load,Path,Image,OUT,ROOT
from build_pickup_rgbd import build
from build_transfer_gallery import BASE,copy


def run(d):
    rows=read(d/'choices.json')
    src=BASE/'click'
    assert len(rows)==len(read(src/'attempts.json'))
    assert sha(Path(__file__).with_name('sam_pair.py'))==read(d/'protocol.json')['code']
    hashes=read(src/'grid/protocol.json')['code']
    assert all(sha(ROOT/k)==value for k,value in hashes.items())
    results=[]
    for row in rows:
        name=row['file']
        mask=d/name/'target.png'
        old=src/'measurements'/name
        assert sha(mask)==row['target_sha']
        before=read(old/'selection.json')
        assert row['obs_sha']==before['ans_sha'] and row['src']==before['request']
        x=np.array(Image.open(mask))>0
        y=np.array(Image.open(old/'target.png'))>0
        assert x.shape==y.shape==(480,640) and not np.any(x&(np.array(Image.open(old/'plate.png'))>0))
        change=int((x^y).sum())
        print(name,'candidate',before['candidate'],'->',row['point'],'area diff',change,flush=True)
        case=dict(name=name,delta=change,chosen=row['point'],old=before['candidate'])
        if change>0:
            folder=d/'measurements'/name
            folder.mkdir(parents=True)
            for f in ('camera.npz','plate.png','photo.png'):
                copy(old/f,folder/f)
            copy(mask,folder/'target.png')
            new=d/'inputs'/name
            new.parent.mkdir(exist_ok=True)
            build(folder,new)
            cluster=load(new/'scene.npz')
            base=load(src/'inputs'/name/'scene.npz')
            assert np.array_equal(cluster['target'],x)
            for f in ('photo','support','depth','K','W'):
                assert np.array_equal(cluster[f],base[f]),f
            case.update(scene=read(new/'identity.json'),plate_pose_diff=float(abs(cluster['plate']-base['plate']).max()))
        else:
            assert np.array_equal(x,y) and row['point']==before['candidate']
            case.update(scene=read(src/'inputs'/name/'identity.json'))
        results.append(case)
    save(d/'decisions.json',results)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    cv2.setNumThreads(1)
    run(BASE/sys.argv[1])
