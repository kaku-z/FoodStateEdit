"""Which observed endpoints must a purely vertical translation sweep through? No trajectory export."""
from overhang_geometry import Scene, NAMES, OUT, np, njit, vertical_lines, Path, save, digest, sys


@njit
def squared_distance(p,vertices,faces):
    """Minimise distance over the face planes with in-triangle feet and all closed edge segments."""
    best = np.inf
    for face in faces:
        a,b,c = vertices[face]
        x,y,z = p-a
        ux,uy,uz = b-a
        vx,vy,vz = c-a
        u2,v2 = ux*ux+uy*uy+uz*uz,vx*vx+vy*vy+vz*vz
        uv = ux*vx+uy*vy+uz*vz
        su,sv = ux*x+uy*y+uz*z,vx*x+vy*y+vz*z
        det = u2*v2-uv*uv
        assert det>0.
        s,t = (su*v2-sv*uv)/det,(sv*u2-su*uv)/det
        if s>=0. and t>=0. and s+t<=1.:
            delta = (x-s*ux-t*vx)**2+(y-s*uy-t*vy)**2+(z-s*uz-t*vz)**2
            best = min(delta,best)
        else:
            for j in range(3):
                start = vertices[face[j]]
                u,v,w = vertices[face[(j+1)%3]]-start
                x,y,z = p-start
                f = max(0.,min(1.,(x*u+y*v+z*w)/(u*u+v*v+w*w)))
                best = min(best,(x-f*u)**2+(y-f*v)**2+(z-f*w)**2)
    return best


def inspect(a):
    F = a.food['faces']
    bot,top,parity,amb = vertical_lines(a.Q,a.V,F)
    assert not amb.any() and (parity%2==0).all()
    holes = np.flatnonzero(np.isfinite(top)&(a.Q[:,2]>top))
    first = a.Q[holes,2]-top[holes]
    assert len(holes)>0 and first.min()>0
    initial = dict(index=int(holes[first.argmin()]), lift_W=float(first.min()),
                   pixel_384=a.pixels[holes[first.argmin()]].tolist())
    sweep = []
    # At height h, the target contains endpoints with odd vertical parity.
    # The ball about an interior point is a lower bound on motion needed to clear it.
    for h in np.arange(1,29)*.005:
        local = a.Q[holes]-[0.,0.,h]
        lo,hi,count,grazing = vertical_lines(local,a.V,F)
        assert np.max(abs(lo-bot[holes]))<1.e-10 and np.max(abs(hi-top[holes]))<1.e-10
        inside = np.flatnonzero((count%2==1)&~grazing)
        row = dict(lift_W=float(h), crossed=int((first<=h).sum()), inside=int(len(inside)),
                   ambiguous=int(grazing.sum()), interior_ball=None)
        if len(inside)>0:
            # A vertical ray gives an upper bound on the nearest surface distance.
            limit = np.minimum(hi-local[:,2],local[:,2]-lo)
            radius = 0.
            for j in inside[np.argsort(-limit[inside])]:
                if limit[j] <= radius:
                    break
                d = np.sqrt(squared_distance(local[j],a.V,F))
                assert 0.<d<=limit[j]+1.e-8
                if d>radius:
                    radius,jj = d,j
            idx = holes[jj]
            row['interior_ball'] = dict(radius_W=float(radius),index=int(idx),
                pixel_384=a.pixels[idx].tolist(),neighbour_W=a.Q[idx].tolist())
        sweep.append(row)
    return dict(name=a.name, input_sha256=a.keys, first=initial, total_under_overhead_points=len(holes),
                normal_translation_only=sweep,
                code_sha256={k:digest(Path(__file__).with_name(k)) for k in ('overhang_geometry.py','overhang_vertical.py')})


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1].isalnum()
    out = OUT/sys.argv[1]
    out.mkdir(parents=True)
    for name in NAMES:
        result = inspect(Scene(name))
        save(out/(name+'.json'),result)
        rows = result['normal_translation_only']
        print(name,'first',result['first'],'maximum ball',max(
              (r for r in rows if r['interior_ball'] is not None),
              key=lambda r:r['interior_ball']['radius_W']),'final',rows[-1],flush=True)
