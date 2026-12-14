"""Run the exact orientation solver on the second scene reconstruction. No change in constraints."""
from ray_batch import T,ROOT,output,json,sys,run

if __name__=='__main__':
    assert __debug__ and len(sys.argv)==2
    work=T/sys.argv[1]
    work.mkdir()
    parent=T/'click'
    grid=json.loads((parent/'grid/attempts.json').read_text('utf8'))
    targets=[dict(key=q['id'],src=str(parent/'inputs'/q['sample']),base=str(parent/'grid'/q['id']))
             for q in grid['rows'] if q['status']=='control']
    assert len(grid['rows'])==18 and grid['n']==len(targets)==11
    output(work/'upstream.json',grid)
    run(work,'plan',targets,[ROOT/'scripts'/(x+'.py') for x in ('solve_ray_motion','ray_lift','com_margin')],1)
