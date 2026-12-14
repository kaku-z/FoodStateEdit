from lift_clock import plans,T,ROOT,sys
from ray_batch import run
if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    stage=sys.argv[2]
    job=dict(plan='closure_lift',render='closure_emit')[stage]
    run(T/sys.argv[1],stage,plans(),[ROOT/'scripts'/(t+'.py') for t in [job,'closure_clock','lift_clock','ray_lift']])
