"""Freeze the original 11 movements and the decision to replan before inference."""
from ray_batch import prior,run,ROOT,T,output,json,sys

if __name__=='__main__':
    assert __debug__
    folder=T/sys.argv[1]
    role=sys.argv[2]
    jobs=prior()
    if role=='plan':
        folder.mkdir()
        run(folder,'plan',jobs,[ROOT/'scripts'/(p+'.py') for p in ['screen_clear','ray_lift','solve_ray_motion']])
        status={j['key']:json.loads((folder/j['key']/'screen.json').read_text())['status'] for j in jobs}
        output(folder/'status.json',status)
        print(status)
    else:
        assert role=='render'
        status=json.loads((folder/'status.json').read_text())
        assert set(status)==set(j['key'] for j in jobs)
        actual=[j for j in jobs if status[j['key']]=='proposed']
        assert len(actual)>0
        print('Rendering changed motion only', [j['key'] for j in actual])
        run(folder,'render',actual,[ROOT/'scripts'/(p+'.py') for p in ['screen_emit','screen_clear','ray_lift']])
