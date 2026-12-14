from lift_clock import plans,T,ROOT,sys,sha,read
from ray_batch import run
from shutil import copyfile

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    job=dict(plan='bounded_lift',render='bounded_emit')[sys.argv[2]]
    out=T/sys.argv[1]
    source=T/'continuous1/clock36.json'
    if sys.argv[2]=='plan':
        out.mkdir()
        copyfile(source,out/'clock.json')
    assert sha(out/'clock.json')==sha(source)
    run(out,sys.argv[2],plans(),[ROOT/'scripts'/(t+'.py') for t in [job,'continuous_clock','clock_limit','lift_clock','ray_lift']])
