"""Check the final pose against the original 384x288 withdrawal proxy and native camera."""
from skewer_core import (np, apply, project, minimum_margin, travel)
from foodstateedit.utensils.projected_pickup import cross_edge
from solve_ray_motion import movement, T61


def carry_gate(g,C):
    # Movement limits were defined on constant phase, including the former
    # zero-view reference. Preserve that definition but use the actual new wrist.
    old,_,_ = g.path(T61,np.zeros(3))
    _,m0,_ = g.path(T61,np.zeros(3))
    _,m,_ = g.path(T61,g.theta)
    assert abs(m0@g.C-old).max()<1.e-8
    orig = movement(old,g.W)
    prior = movement(m0@C,g.W)
    post = movement(m@C,g.W)
    K = g.scene['K']
    F = project(g.V,K)
    src = project(g.V.mean(0),K)
    radius = .5*np.linalg.norm(np.ptp(F,axis=0))
    end = m[-1]@C
    final = project(apply(m[-1],g.V),K)
    sep = float(np.maximum(final.min(0)-F.max(0),F.min(0)-final.max(0)).max())
    V = g.tool['vertices']
    line = np.linspace([0.,0.,0.],V[np.argmin(V[:,0])],70)
    body = project(apply(end,np.concatenate([V,line])),K)
    work = body[:len(V)][V[:,0]>-.19*g.W]
    close = np.linalg.norm(body-src,axis=1).min()/radius
    edge = cross_edge(end,K,384)
    side = project(travel(g.bound@C,g.hull),g.K)
    outside = side[...,0].max(1)
    assert np.all(outside>640.)
    heel = g.mid-.75*g.W*C[:3,0]
    checks = dict(
        heel=bool(heel[2]>.04*g.W and project(heel,K)[0]>project(g.mid,K)[0]),
        wrist=post['wrist_jerk']<=1.25*prior['wrist_jerk'],
        spin=post['angular_peak']<=1.15*prior['angular_peak'],
        edge=.07*288<edge<.93*288,
        food_margin=minimum_margin(final,384,288)>=11.,
        separation=sep>=6., across=body[:,0].max()>=384. and body[:,0].min()<=332.,
        work=minimum_margin(work,384,288)>=10., clearance=close>=.9)
    return dict(failed=[key for key,v in checks.items() if not v],exact=checks,
        separation_px384=sep,food_margin_px384=minimum_margin(final,384,288),
        head_margin_px384=minimum_margin(work,384,288),edge_y384=edge,clearance_radius=close,
        min_actual_right_x640=outside.min(),original=orig,unturned=prior,turned=post)
