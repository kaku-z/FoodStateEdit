"""Bind the physical and optical solvers, without relaxing either acceptance rule."""
from ray_batch import ROOT,T,output,run,sys,json


def pair(tag,group):
    work=T/tag
    work.mkdir()
    settings=json.loads((T/group/'chosen.json').read_text('utf8'))
    items=[]
    for spec in settings:
        key,src,base=spec['key'],T/spec['source'],T/spec['folder']
        assert (base/'complete.json').is_file(),key
        assert (src/'identity.json').is_file()
        items.append(dict(key=key,src=str(src),base=str(base)))
    assert len(items)==len(set(r['key'] for r in items))>0
    for stage,names in [('plan',['solve_ray_motion','ray_lift','com_margin']),
                        ('render',['render_ray_motion','solve_ray_motion','ray_lift'])]:
        run(work,stage,items,[ROOT/'scripts'/(t+'.py') for t in names])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    pair(*sys.argv[1:])
