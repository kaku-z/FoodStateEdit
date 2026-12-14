"""Six fixed fork actions, using the old control and ray1 as endpoints."""
from ray_batch import run,prior,T,ROOT,sys

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    work=T/sys.argv[1]
    stage=sys.argv[2]
    items=[r for r in prior() if r['key'].endswith('_fork')]
    assert len(items)==6
    if stage=='plan':
        work.mkdir()
    else:
        assert stage=='render' and work.is_dir()
    scripts={'plan':['relief_balance','solve_ray_motion','ray_lift'],'render':['render_ray_motion','solve_ray_motion','ray_lift']}
    run(work,stage,items,[ROOT/'scripts'/(n+'.py') for n in scripts[stage]],2)
