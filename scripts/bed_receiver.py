"""A static pre-render receiver driven by exterior colours, contact gradients and texture spectra.

Call after complete_surfaces. Only the returned clean field is new. The input camera,
lighting, motion, atlas, static exterior and geometry remain untouched.
"""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def smooth01(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def chroma(q):
    return q - q.mean(axis=-1, keepdims=True)


def released_base(cam, clean):
    """Factor the common exp(-gain * current_shadow) out of native_pickup.receiver.

    At release=1 the non-restored neighbours contribute photo * exp(gain*old_shadow).
    These are Dirichlet observations only. Never write them to the exterior.
    """
    inside = cam['region']
    assert inside.dtype == bool and np.all(inside[cam['target']])
    reference = clean.astype(np.float64)
    old = cv2.resize(cam['old_visibility'], (640,480), interpolation=cv2.INTER_LINEAR).astype(float)
    reference[~inside] = cam['high'][~inside]*np.exp(float(cam['shadow_gain'])*old[~inside,None])
    assert reference.shape == (480,640,3) and np.isfinite(reference).all()
    return reference


def observations(cam, state, plate):
    photo, target, clean = cam['high'], cam['target'], cam['clean']
    assert photo.shape == clean.shape == (480, 640, 3)
    assert target.shape == plate.shape == cam['region'].shape == photo.shape[:2]
    assert target.dtype == plate.dtype == cam['region'].dtype == bool and not (target & plate).any()
    assert target.sum() > 100 and plate.sum() > 100 and np.all(cam['region'][target])
    assert photo.dtype == np.uint8 and clean.dtype == np.float32 and np.isfinite(clean).all()
    depth = state['original_depth']
    assert depth.shape == cam['old_visibility'].shape == (288,384)
    assert np.isfinite(depth).all() and (depth>0).all() and state['intrinsics'].shape == (3,3)
    assert cam['origin'].shape == (3,) and cam['axes'].shape == (3,3) and cam['W']>0
    y,x = np.mgrid[:288,:384]
    rays = np.stack([x+.5,y+.5,np.ones_like(x)], -1) @ np.linalg.inv(state['intrinsics']).T
    h = cv2.resize((rays*depth[...,None]-cam['origin']) @ cam['axes'][:,2] / cam['W'], (640,480))
    low = .25 * np.median(h[target])
    R = np.sqrt(target.sum()/np.pi)
    gap = distance_transform_edt(~target)
    donors = (gap>3.) & (gap<.65*R) & (abs(h)<low)
    assert low>0 and donors.sum()>120 and not (target & donors).any()
    # Only observed, geometrically low neighbours supply texture and tone.
    # Lift the known shadow here, before the native receiver casts the moving shadow.
    exposed = np.zeros_like(photo, dtype=np.float64)
    visibility = cv2.resize(cam['old_visibility'], (640,480)).astype(float)
    assert np.isfinite(visibility).all() and 0. < cam['shadow_gain'] < 1.
    exposed[donors] = photo[donors]*np.exp(cam['shadow_gain']*visibility[donors,None])
    q = np.log(exposed[donors]+8.)
    centre = np.median(q, axis=0)
    base = np.median(np.log(photo[plate].astype(float)+8.), axis=0)
    distance = np.linalg.norm(chroma(centre-base))
    coat = float(smooth01((distance-.10)/.28))
    dc = np.linalg.norm(chroma(q-centre), axis=1)
    threshold = np.clip(2.*np.median(dc), .20, .35)
    trusted = np.zeros_like(target)
    trusted[donors] = (dc<=threshold) & (np.abs((q-centre).mean(axis=1))<=.46)
    assert trusted.sum()>120 and not (trusted & target).any()
    tone = np.median(np.log(exposed[trusted]+8.), axis=0)
    return dict(trusted=trusted, exposed=exposed, tone=tone, radius=R, coating=coat,
                contrast=float(distance), height_limit=float(low), raw_count=int(donors.sum()))


def membrane(mask, clean, obs):
    """Screened Dirichlet extension after subtracting the bare-surface gradient field."""
    y,x = np.nonzero(mask)
    assert y.min()>2 and y.max()<477 and x.min()>2 and x.max()<637
    g = np.log(clean.astype(float)+8.)
    k = obs['coating']
    n = len(y)
    ids = np.full(mask.shape,-1,np.int32)
    ids[y,x] = np.arange(n)
    # A remote extrapolation has larger uncertainty. Let exterior contact
    # values control it instead of imposing one colour over the whole bed.
    gap = distance_transform_edt(~obs['trusted'])[mask]
    rho = 2.+.18*obs['radius']+.35*gap
    tau = 1./rho**2
    outer = np.zeros((n,3))
    slope_target = np.zeros_like(outer)
    degree = np.zeros(n)
    rc = [(np.arange(n), np.arange(n), np.full(n,4.))]
    for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
        near = ids[y+dy,x+dx]
        interior = np.flatnonzero(near>=0)
        rc.append((interior, near[interior], -np.ones(len(interior))))
        edge = np.flatnonzero(near<0)
        u,v = y[edge]+dy,x[edge]+dx
        a,b = g[u+dy,v+dx],g[u,v]
        # Do not read through a notch in the silhouette for a slope constraint.
        measured = ~mask[u+dy,v+dx]
        slope = measured[:,None]*np.clip(b-a,-.10,.10)
        outer[edge] += k*b
        slope_target[edge] += k*(b+slope)
        degree[edge] += 1.
    i,j,w = [np.concatenate(cols) for cols in zip(*rc,strict=True)]
    L = coo_matrix((w,(i,j)), shape=(n,n)).tocsc()
    # Square the Laplacian for curvature regularity, including the exterior
    # values in the Laplacian residual. A second term fits the contact slope.
    bend, slope_weight = 2.,4.
    system = L+bend*(L@L)+diags(tau+slope_weight*degree)
    rhs = tau[:,None]*k*obs['tone'] + outer + bend*(L@outer) + slope_weight*slope_target
    z = spsolve(system,rhs)
    assert z.shape==(n,3) and np.isfinite(z).all()
    err = float(np.max(abs(system@z-rhs)))
    assert err < 1.e-9
    return (1.-k)*g[y,x]+z, dict(radii=np.quantile(rho,[.05,.5,.95]).tolist(), max_residual=err)


def surface_detail(mask, obs):
    """Preserve joint colour power spectra with a shared phase at each spatial frequency."""
    trusted, exposed = obs['trusted'], obs['exposed']
    y,x = np.nonzero(trusted | mask)
    box = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    valid, use = trusted[box], mask[box]
    k = obs['coating']
    sigma = 1.6 + .21*obs['radius']*k
    blur = lambda a: cv2.GaussianBlur(a,(0,0),sigma)
    w = valid.astype(float)
    mass = blur(w)
    q = np.zeros((*w.shape,3),float)
    q[valid] = np.log(exposed[trusted]+8.)
    assert mass[valid].min()>0
    residual = q[valid]-blur(q)[valid]/mass[valid,None]
    residual = residual - np.average(residual, axis=0, weights=mass[valid])
    residual = np.clip(residual,*np.quantile(residual,[.005,.995],axis=0))
    samples = np.zeros_like(q)
    taper = smooth01(distance_transform_edt(valid)/(2.+.13*obs['radius']))
    area = np.square(taper[valid]).sum()
    assert area > 20.
    samples[valid] = residual*taper[valid,None]
    samples /= np.sqrt(area/w.size)
    rng = np.random.default_rng(1138)
    freq = np.fft.rfft2(rng.standard_normal(w.shape))
    assert abs(freq).min()>0.
    unit = freq/abs(freq)
    spectrum = np.fft.rfft2(samples, axes=(0,1))
    spectrum[0,0] = 0.
    v = np.fft.irfft2(spectrum*unit[...,None],s=w.shape, axes=(0,1))
    # Slow hue changes in a coating should come from the contact extension,
    # not from independent, large colour speckles. Keep high frequencies.
    v = cv2.GaussianBlur(v,(0,0),.55)
    macro = cv2.GaussianBlur(v,(0,0),.035*obs['radius'])
    v = (v-k*(.55*macro+.35*chroma(macro)))[use]
    assert v.shape == (int(mask.sum()),3) and np.isfinite(v).all()
    # Partially restore the observed non-Gaussian histogram without tile replication.
    b = v.mean(axis=1)
    r = residual.mean(axis=1)
    rank = np.argsort(np.argsort(b,kind='stable'),kind='stable')
    v += (.55-.32*k)*(np.quantile(r, (rank+.5)/len(rank))-b)[:,None]
    v -= v.mean(axis=0)
    alpha = smooth01((distance_transform_edt(mask)[mask]-2.)/(3.+.05*obs['radius']))
    v *= ((.5+.70*k)*alpha)[:,None]
    return v, dict(seed=1138, sigma=sigma, donor_log_rms=float(np.sqrt((residual**2).mean())),
                   detail_log_rms=float(np.sqrt((v**2).mean())))


def complete_receiver(cam, state, plate):
    """Return (float32 receiver, telemetry). Never modify camera fields in place."""
    obs = observations(cam, state, plate)
    mask, old = cam['target'],cam['clean']
    mean, solve = membrane(mask, released_base(cam, old), obs)
    detail, synth = surface_detail(mask,obs)
    new = old.copy()
    proposal = np.exp(mean+detail)-8.
    assert proposal.shape == (int(mask.sum()),3) and np.isfinite(proposal).all()
    new[mask] = proposal.clip(0.,255.).astype(np.float32)
    delta = float(np.abs(new[mask]-old[mask]).mean())
    assert delta>0 and np.isfinite(new).all() and np.array_equal(old[~mask],new[~mask])
    return new, dict(donors=obs['raw_count'], trusted=int(obs['trusted'].sum()), chroma_distance=obs['contrast'],
                     coating=obs['coating'], tone=(np.exp(obs['tone'])-8.).tolist(), height_limit=obs['height_limit'],
                     clipped_values=int(((proposal<0)|(proposal>255)).sum()), solve=solve, detail=synth,
                     delta_l1=delta, changed=int(np.any(new!=old,axis=-1).sum()))

