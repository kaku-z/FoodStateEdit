"""Keep the handles in front of the camera on entry, preserving every contact pose."""
import numpy as np
from force_motion import entry_window
from force_balance import H,MU,BUDGET
from foodstateedit.utensils.natural_motion import apply,ry
from foodstateedit.utensils.contact_actions import smooth
from foodstateedit.utensils.equilibrium_pinch import OPENING,PRESS
from foodstateedit.utensils.pressure_contact import squeeze,gap
from foodstateedit.utensils.swept_pinch import axes
from foodstateedit.utensils.shaft_obstacles import approach,check_path


def wrist_entry(d,path):
    """Solve one bounded pitch adjustment over the precontact interval only."""
    t = np.arange(0.,9.+1./96,1./48)
    state = [path(u) for u in t]
    tools = np.stack([m['vertices'] for m,p,l in state])/d.W
    P = np.stack([p for m,p,l in state])
    assert tools.shape==(433,124,3) and P.shape==(433,4,4)
    assert np.allclose(np.stack([l for m,p,l in state]),np.eye(4))
    gain = 1.-smooth(t/9.)
    # Each transformed depth is A + B cos(theta) + C sin(theta).
    a = P[:,2,3,None]/d.W+P[:,2,1,None]*tools[:,:,1]
    b = P[:,2,0,None]*tools[:,:,0]+P[:,2,2,None]*tools[:,:,2]
    c = P[:,2,2,None]*tools[:,:,0]-P[:,2,0,None]*tools[:,:,2]
    depth0 = (a+b).min(1)
    assert depth0[-1]>.05
    for correction in np.arange(0.,26.01,.25):
        r = np.deg2rad(correction*gain[:,None])
        depth = (a+b*np.cos(r)+c*np.sin(r)).min(1)
        if np.min(depth-.05-.025*gain)>.0:
            break
    else:
        return None,dict(rejected='handle_depth',original_min_W=float(depth0.min()),
                         best_min_W=float(depth.min()),time12=float(t[depth.argmin()]))
    def amended(u):
        m,p,l = path(u)
        if u<9.:
            p = p.copy()
            p[:3,:3] = p[:3,:3]@ry(-correction*(1.-smooth(u/9.)))
        return m,p,l
    check = np.array([apply(p,m['vertices'])[:,2].min()/d.W for m,p,l in map(amended,t)])
    assert np.max(np.abs(check-depth))<1.e-10
    corrected,report = entry_window(d,amended)
    report.update(pitch_correction_deg=float(correction),pitch_end_t12=9.,
                  before_min_depth_W=float(depth0.min()),after_min_depth_W=float(depth.min()))
    return corrected,report


def bind(d,candidate,row,plan):
    # The native squeeze computes both contact roots and the food-aware approach.
    # Recheck the entire entry after rolling off the initial wrist correction.
    cost,P,width,pair,geometry = candidate
    flight_path,_,_,evidence,actual = plan
    selection = dict(friction=MU,tolerance_W=[H,.001],plate_m=.25,budget_mg=BUDGET,
                     geometry_id=row['id'],pressure=row,preview=evidence,transfer=actual)
    def select(c):
        assert c is d.cam
        return P,width,pair,dict(geometry,cost=float(cost),selection=selection)
    raw,stats = squeeze(d.cam,compression=PRESS,select=select,max_opening=OPENING)
    entry,window = wrist_entry(d,raw)
    if entry is None:
        return None,window
    print('entry correction',window,flush=True)
    insertion,lift = approach(d.cam,d.scene,entry,lead=True)
    clearance = check_path(d.cam,d.scene,insertion,stop=15)
    if min(clearance['minimum'])<=0.:
        return None,dict(rejected='neighbour_at_entry',gap_W=clearance['minimum'])
    tool,p0,m0 = flight_path(15.)
    jaw,p1,m1 = insertion(15.)
    assert np.max(abs(jaw['vertices']-tool['vertices']))<1.e-9*d.W
    assert np.allclose(p0,p1) and np.allclose(m0,m1)
    lowest = np.inf
    floor = np.inf
    depth = np.inf
    for t in np.linspace(0.,15.,481):
        mesh,p,m = insertion(t)
        world = apply(p,mesh['vertices'])
        floor = min(floor,np.min((world-d.cam['origin'])@d.n)/d.W)
        depth = min(depth,np.min(world[:,2])/d.W)
        pts = apply(np.linalg.solve(p,m),d.cloud)/d.W
        lowest = min(lowest,min(gap(pts,r,np.zeros(3)) for r in axes(mesh,d.W)))
    window.update(min_depth_W=float(depth),min_floor_W=float(floor),min_gap_W=float(lowest))
    if lowest<=-H or floor<=0. or depth<=.05:
        return None,dict(window,rejected='entry_geometry')
    return insertion,dict(stats,open_tip_window=window,neighbours=clearance,entry_above_neighbours=lift)
