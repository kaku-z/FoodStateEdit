"""Read-only comparison of completed controls against the original failed pose record."""
from collections import Counter
from entry_analyze import T,OUT,SRC,np,sys,read,save,sha,load,project


def handles(cam,folder):
    m = load(folder/'motion.npz')
    P = m['poses_camera']
    V = m['tool_vertices']@P[:,:3,:3].transpose(0,2,1)+P[:,None,:3,3]
    uv = project(V,cam)
    assert uv.shape==(65,V.shape[1],2) and np.isfinite(uv).all()
    right = uv[:,:,0].max(1)
    return dict(motion_sha256=sha(folder/'motion.npz'),rightmost_px=right.tolist(),
                inside_frames=np.flatnonzero(right<640.).tolist(),minimum_rightmost_px=float(right.min()))


def compare(name,final,diagnostic,out):
    out.mkdir(parents=True)
    src = SRC/name
    old = T/'dev_extra/grid'/(name+'_fork')
    assert not (old/'complete.json').exists()
    assert read(old/'request.json')==read(final/'request.json')
    record = read(final/'verified.json')
    for fname in ('control.npz','motion.npz','complete.json'):
        assert sha(final/fname)==record[fname.split('.')[0]+'_sha256']
    X = load(src/'scene.npz')
    K = np.diag([5/3,5/3,1.])@X['K']
    before,after = handles(K,old),handles(K,final)
    runs = read(diagnostic/'selection.json')
    assert len(runs['attempts'])==runs['candidates'] and not runs['accepted']
    rejected = Counter(row['veto'] for row in runs['attempts'])
    clear = max(r['ready']['gap_W'] for r in runs['attempts'] if r['veto']=='ready')
    verdict = dict(rejected=dict(rejected),max_ready_gap_W=clear)
    save(out/'comparison.json',dict(before=before,after=after,handle_test=verdict,
                                   default_ledger_sha256=sha(old.parent/'attempts.json')))
    for row in (before,after):
        print(row['inside_frames'],row['minimum_rightmost_px'])
    print(verdict,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==5 and all(v.isalnum() for v in sys.argv[1:])
    key = sys.argv[4]+'_fork'
    compare(sys.argv[4],OUT/sys.argv[1]/key,OUT/sys.argv[2]/key,OUT/sys.argv[3]/key)
