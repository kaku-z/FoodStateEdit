"""Unloaded approach to first contact and return. The selected item never leaves its initial support."""
from overhang_support import (Scene, OUT, Path, np, tool_axes, edges, max_raise, signed_gap, project,
                              pose, sys, save, digest)
from foodstateedit.video.contour_render import raster_depth_normal
import json


def approach(a,static):
    v,F = a.steel['vertices'],a.steel['faces']
    ff = a.food['faces']
    te,fe = edges(F),edges(ff)
    yaw = static['heading_deg']
    flat = tool_axes(a.n,yaw,0)
    back = -flat[:,0]
    A = np.column_stack([flat[:,1],a.n,back])
    food = (a.food['vertices_source']-a.B)@A/a.W
    lateral = -static['base_center_tool_xy_W'][1]
    # First intersection under pure axial translation, using both meshes and all edge pairs.
    trials = []
    for pitch in (23,28,32,41,50):
        R = tool_axes(a.n,yaw,pitch)
        z = .0002-(v@(R.T@a.n)).min()
        shell = v@R.T@A+[lateral,z,0.]
        d,x,h = max_raise(shell,F,te,food,ff,fe)
        assert np.isfinite(d) and h>0.
        trials.append(dict(pitch_deg=pitch, axial_offset_W=d, lateral_contact_W=x, height_W=h))
    chosen = min(trials,key=lambda q:q['height_W'])
    assert chosen['height_W']<.002
    R = tool_axes(a.n,yaw,chosen['pitch_deg'])
    z = .0002-(v@(R.T@a.n)).min()
    touch = a.B/a.W+A@np.array([lateral,z,chosen['axial_offset_W']])
    base = v@R.T+touch
    moved = (base-a.B/a.W)@A
    assert abs(max_raise(moved,F,te,food,ff,fe)[0])<1.e-10
    K = a.K
    angle = 640.-K[0,2]
    width = K[0,0]*back[0]-angle*back[2]
    assert width>0.
    travel = (angle*base[:,2]-K[0,0]*base[:,0]).max()/width+.015
    assert travel>.08
    # The lower envelope of a linearly translated triangle is attained on a prism face.
    j,k = te.T
    n = len(v)
    sweep_faces = np.vstack((F,F+n,np.c_[j,k,n+j],np.c_[j+n,k+n,k]))
    def plate(X):
        return (X-a.o/a.W)@a.U
    def clearance(x,y):
        return signed_gap(a.Q,plate(np.vstack([x,y])),sweep_faces)
    far = base+travel*back
    assert project(far,K)[:,0].min()>640.
    straight = clearance(base,far)
    assert np.isfinite(straight)
    # Stop the descent outside the load projection; retain the full original neighbour columns.
    stops = []
    for reach in (.08,.06,.04,.02,.01,.005):
        waypoint = base+reach*back
        gap = clearance(base,waypoint)
        food_gap = -max_raise(plate(waypoint),F,te,a.V,ff,fe)[0]
        if gap>.001 and food_gap>.001:
            stops.append((reach,waypoint,gap,food_gap))
    assert stops
    reach,waypoint,gap,food_gap = stops[0]
    overhead = max(.002-clearance(waypoint,far),a.V[:,2].max()+.002)
    knots = np.stack([far+overhead*a.n,waypoint+overhead*a.n,waypoint,base])
    assert knots[:,:,2].min()>0. and project(knots[0],K)[:,0].min()>640.
    assert plate(knots)[:,:,2].min()>.00019
    gaps = [clearance(x,y) for x,y in zip(knots[:-1],knots[1:],strict=True)]
    assert min(gaps)>.001
    # Fixed orientation, each segment may use a clamped quintic scalar clock.
    poses = [pose(R,a.W*(x[0]-v[0]@R.T)) for x in knots]
    assert all(np.max(abs(v@P[:3,:3].T+P[:3,3]/a.W-x))<1.e-10 for P,x in zip(poses,knots,strict=True))
    mask = a.x['target']
    depth = raster_depth_normal(a.food['vertices_source'],ff,K,640,480)[0]
    assert np.all(np.isfinite(depth[mask]))
    def view(X):
        steel = raster_depth_normal(X*a.W,F,K,640,480)[0]
        return dict(tool_footprint=int(np.isfinite(steel).sum()),
                    on_source=int(np.isfinite(steel[mask]).sum()),
                    in_front_of_source=int((steel[mask]<depth[mask]).sum()))
    samples = []
    for i in range(3):
        for u in range(32):
            t = u/32
            alpha = t**3*(10.-15.*t+6.*t*t)
            samples.append(view(knots[i]+alpha*(knots[i+1]-knots[i])))
    samples.append(view(base))
    assert samples[0]['tool_footprint']==0 and samples[-1]['tool_footprint']>0
    def display(x):
        assert np.isfinite(x) or np.isposinf(x)
        return float(x) if np.isfinite(x) else None
    return dict(status='unloaded first contact only, no admissible binding or loaded exit',
                heading_deg=yaw,first_contact_tests=trials,chosen=chosen,straight_low_gap_W=straight,
                horizontal_reach_W=travel,close_reach_W=reach,overhead_W=overhead,
                waypoints_camera=[P.tolist() for P in poses],reverse='same segments, unloaded, source unchanged',
                segment_gaps_W=list(map(display,gaps)),descent_food_gap_W=display(food_gap),
                min_plate_W=float(plate(knots)[:,:,2].min()),source_pixels=int(mask.sum()),
                max_tool_in_front_of_source=max(x['in_front_of_source'] for x in samples),
                same_source_pixels_after_return=int(mask.sum()),source_audit=samples)


if __name__=='__main__':
    assert len(sys.argv)==3 and all(k.isalnum() for k in sys.argv[1:])
    dest = OUT/sys.argv[2]
    dest.mkdir(parents=True)
    a = Scene('s08')
    src = OUT/sys.argv[1]/'s08.json'
    prior = json.loads(src.read_text(encoding='utf8'))
    assert prior['input_sha256']==a.keys
    r = approach(a,prior['rejected_examples']['framed_clear_endpoint_screen'])
    print({k:v for k,v in r.items() if k not in ('source_audit','waypoints_camera')},flush=True)
    hashes = {k:digest(Path(__file__).with_name(k)) for k in
              ('overhang_geometry.py','overhang_support.py','overhang_entry.py')}
    save(dest/'unloaded.json',dict(r,code_sha256=hashes,input_sha256=a.keys,prior_static_sha256=digest(src)))
