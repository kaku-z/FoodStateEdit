"""Budget the exact pressure tests after an unchanged broad Sobol screen."""
from pinch_floor import np,pinch_approach,save,prepare,argparse,run_batch


def run(a):
    folder,keys,x,d,distance = prepare(a.scene,a.tag,vars(a))
    trial = pinch_approach.propose(a.level,a.seed)
    batch,trace = pinch_approach.dense(d,trial)
    save(folder/'counts.json',trace)
    assert batch is not None
    np.savez_compressed(folder/'dense.npz',**batch)
    order = np.argsort(batch['score'])
    if len(order)>a.quota:
        n = int(.7*a.quota)
        pick = np.r_[order[:n],np.random.default_rng(a.seed).choice(order[n:],a.quota-n,replace=False)]
    else:
        pick = np.arange(len(order))
    save(folder/'pressure_ids.json',pick.tolist())
    run_batch(folder,d,{k:v[pick] for k,v in batch.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('potato','broccoli','pineapple'))
    p.add_argument('tag')
    p.add_argument('--seed',type=int,default=8451)
    p.add_argument('--level',type=int,default=18)
    p.add_argument('--quota',type=int,default=180)
    run(p.parse_args())
