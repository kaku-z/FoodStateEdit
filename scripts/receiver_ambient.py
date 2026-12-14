"""Static receiver prediction. All camera, texture, wall and geometry fields remain read-only."""
import cv2
import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt as edt
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from bed_receiver import observations, released_base, complete_receiver, smooth01


@njit(cache=False)
def horizon(uv, depth, heights, steps, dirs, angles):
    """Sample in physical plate-plane units and project each shell through the calibrated pinhole."""
    fields = np.zeros((len(uv), 3), np.float64)
    size_y, size_x = heights.shape
    for i in range(len(uv)):
        z = depth[i]
        u, v = uv[i,0]*z, uv[i,1]*z
        receiver = heights[int(uv[i,1]),int(uv[i,0])]
        for j in range(len(dirs)):
            tx, ty, tz = dirs[j]
            slope = 0.
            for r in steps:
                w = z+r*tz
                if w <= 0.:
                    break
                a, b = (u+r*tx)/w-.5, (v+r*ty)/w-.5
                if not (0. <= a < size_x-1 and 0. <= b < size_y-1):
                    break
                x, y = int(a), int(b)
                fx, fy = a-x, b-y
                h = ((1.-fx)*heights[y,x]+fx*heights[y,x+1])*(1.-fy)
                h += ((1.-fx)*heights[y+1,x]+fx*heights[y+1,x+1])*fy
                slope = max(slope,(h-receiver)/r)
            # Integrated cosine irradiance above the horizon of this sector.
            visible = 1./(1.+slope*slope)
            fields[i,0] += visible
            fields[i,1] += visible*angles[j,0]
            fields[i,2] += visible*angles[j,1]
    return fields/len(dirs)


def evidence(cam, state, obs):
    m, o, axes = cam['target'], cam['origin'], cam['axes']
    n, W = axes[:,2], float(cam['W'])
    assert np.allclose(axes.T@axes, np.eye(3)) and W>0
    K = state['intrinsics']
    y,x = np.mgrid[:288,:384]
    rays = np.stack([x+.5,y+.5,np.ones_like(x)],-1) @ np.linalg.inv(K).T
    h = cv2.resize((rays*state['original_depth'][...,None]-o)@n/W, (640,480))
    h0 = float(np.median(h[m]))
    assert h0>0. and h.shape==m.shape and np.isfinite(h).all()
    d = edt(~m)
    ref = released_base(cam, cam['clean'])
    color = np.exp(obs['tone']) - 8.
    assert np.isfinite(color).all() and (color>0).all()
    image = np.zeros_like(ref)
    old = cv2.resize(cam['old_visibility'], (640,480)).astype(float)
    image[~m] = cam['high'][~m] * np.exp(cam['shadow_gain']*old[~m,None])
    assert not image[m].any()
    scale, valid = reflectance(image, color)
    R = obs['radius']
    # Remove shallow plate tilt errors and halos from depth interpolation before azimuthal integration.
    elevated = np.clip(h-.18*h0, 0., 2.*h0)*smooth01((h/h0-.18)/.50)
    k = 2*round(.10*R)+1
    elevated[m] = 0.
    high = cv2.morphologyEx(elevated,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    H = cv2.GaussianBlur(high,(0,0),float(cam['psf']))
    H[m] = 0.
    assert np.isfinite(H).all() and H.min()>=0 and H.max()>0
    return dict(height=H, raw_height=h, h0=h0, distance=d, reference=ref, light=image,
                confidence=valid, scale=scale, color=color, radius=R)


def reflectance(rgb, color):
    """Distance to the measured RGB ray, with read noise and chromatic spread."""
    alpha = (rgb@color)/(color@color)
    deviation = np.linalg.norm(rgb-alpha[...,None]*color,axis=-1)
    error = deviation / (7. + .045*np.linalg.norm(color)*alpha)
    return alpha, np.exp(-.5*error*error)


def angular(cam, state, data):
    m = cam['target']
    norm, W = cam['axes'][:,2], float(cam['W'])
    K = np.diag([5./3.,5./3.,1.]) @ state['intrinsics']
    selected = data['distance'] <= 1.05*data['radius']
    y,x = np.where(selected)
    uv = np.c_[x+.5,y+.5,np.ones(len(y))]
    rays = uv @ np.linalg.inv(K).T
    depth = (norm@cam['origin'])/(rays@norm)
    assert np.isfinite(depth).all() and (depth>0).all()
    px = np.median(depth[m[selected]])/np.sqrt(K[0,0]*K[1,1])/W
    steps = np.geomspace(1.5,3.*data['radius'],26)*px
    a = (np.arange(40)+.5)*2.*np.pi/40.
    angles = np.stack([np.cos(a),np.sin(a)],1)
    dirs = W*angles @ cam['axes'][:,:2].T @ K.T
    features = horizon(uv,depth,data['height'],steps,dirs,angles)
    assert features.shape==(len(x),3) and np.isfinite(features).all() and (features[:,0]>0.).all()
    assert np.all(np.linalg.norm(features[:,1:],axis=1) <= features[:,0]+1.e-9)
    packed = np.zeros((*m.shape,3))
    packed[selected] = features
    # Pixel integration and finite azimuth sampling.
    blur = max(float(cam['psf']), .05*data['radius'])
    w = cv2.GaussianBlur(selected.astype(float),(0,0),blur)
    packed[selected] = cv2.GaussianBlur(packed,(0,0),blur)[selected] / w[selected,None]
    assert packed[m,0].max()<=1.+1.e-12 and np.ptp(packed[m,0])>.001
    return packed, dict(directions=len(a), steps=len(steps), px_W=float(px),
                        evaluated=len(x), radius_W=steps[[0,-1]].tolist(), psf=blur)


def absorption(data):
    """Empirical log-channel response to illumination and local film thickness."""
    m = (data['distance']>2.5) & (data['distance']<data['radius'])
    c = data['color']
    alpha = data['scale'][m]
    w = (data['confidence'][m]**2)/(1.+(data['raw_height'][m]/(.5*data['h0']))**4)
    assert w.sum()>30.
    t = np.log((alpha+8./np.linalg.norm(c))/(1.+8./np.linalg.norm(c)))
    y = np.log((data['light'][m]+8.)/(c+8.))
    t -= np.average(t,weights=w)
    y -= np.average(y,axis=0,weights=w)
    ridge = .05**2*w.sum()
    response = (t@(w[:,None]*y)+ridge)/(np.dot(w,t*t)+ridge)
    assert np.isfinite(response).all()
    return np.clip(response,0.,2.)


def samples(cam, data):
    """Visible support candidates and exposure residuals used to calibrate the moments."""
    gap = data['distance']
    use = (gap>0.) & (gap<data['radius'])
    assert not np.any(use & cam['target'])
    shade = data['scale'][use]
    strength = np.linalg.norm(data['color'])
    eps = 8./strength
    t = np.log((shade+eps)/(1.+eps))
    conf = data['confidence'][use]
    weight = conf*np.exp(-gap[use]/(.55*data['radius'])) / (1.+(data['raw_height'][use]/(.5*data['h0']))**4)
    assert weight.sum()>50. and np.isfinite(weight).all()
    return use,t,weight


def features(points):
    vis = .04+.96*points[:,0]
    return np.column_stack([np.ones(len(vis)),np.log(vis),.96*points[:,1:]/vis[:,None]])


def directional_fit(X,t,weight):
    """Regularized, robust exposure fit with bounded directional moments."""
    assert X.shape==(len(t),4) and t.shape==weight.shape and weight.sum()>0.
    reg = np.diag([.10, .025, .20, .20])*weight.sum()
    prior = np.array([0., 1./2.2, 0., 0.])
    w = weight.copy()
    for _ in range(6):
        z = np.linalg.solve(X.T@(w[:,None]*X)+reg,X.T@(w*t)+reg@prior)
        z[1] = np.clip(z[1],0.,1.5)
        z[2:] *= min(1.,.9*z[1]/max(np.linalg.norm(z[2:]),1.e-10))
        w = weight/np.maximum(1.,abs(t-X@z)/.18)
    assert z.shape==(4,) and np.isfinite(z).all() and w.sum()>0.
    return z,w


def fit(cam, data, field):
    """Predict colour from exterior support and local angular coverage."""
    use,t,weight = samples(cam,data)
    X = features(field[use])
    z,w = directional_fit(X,t,weight)
    gap = data['distance']
    proposal = cam['clean'].astype(float).copy()
    area = gap<data['radius']
    alpha = features(field[area])@z
    response = absorption(data)
    proposal[area] = np.maximum(0.,np.exp(alpha[:,None]*response)*(data['color']+8.)-8.)
    assert np.isfinite(proposal).all() and proposal.min()>=0.
    record = dict(candidates=int(use.sum()), weight=float(weight.sum()), robust_weight=float(w.sum()),
            log_mae=float(np.average(abs(t-X@z),weights=weight)), coefficients=z.tolist(), channel_response=response.tolist(),
            visibility_quantiles=np.quantile(field[cam['target'],0],[.05,.25,.5,.75,.95]).tolist(),
            prior_log_mae=float(np.average(abs(t),weights=weight)))
    return proposal,record


def coverage(cam,data):
    """Precision of the local support evidence outside the old reconstruction region."""
    gap = data['distance']
    ring = (gap>0.) & (gap<=.25*data['radius'])
    untouched = ~cam['region']
    _, conf = reflectance(data['reference'][ring],data['color'])
    assert len(conf)>50 and np.isfinite(conf).all() and conf.sum()>0
    observed = float(np.sum(conf**2 * untouched[ring]))
    # Four fitted exposure terms consume four reliable observations.
    reliability = max(0.,observed-4.) / float(np.sum(conf**2))
    gain = reliability**2 / (reliability**2 + (1./8.)**2)
    return gain, dict(eligible=int(ring.sum()), unmodified=int(untouched[ring].sum()),
                      effective_samples=observed, measured_fraction=reliability, information_gain=gain)


def albedo(cam,data,forecast):
    """Estimate the slow residual chromaticity and irradiance from observed neighbouring support."""
    m = cam['target']
    gap = data['distance']
    use = (gap>2.5) & (gap<data['radius'])
    ratio = np.zeros_like(forecast)
    ratio[use] = np.log((data['light'][use]+8.)/(forecast[use]+8.))
    w = use*data['confidence']/(1.+(data['raw_height']/(.5*data['h0']))**4)
    assert not w[m].any() and w.sum()>100
    sigma = .43*data['radius']
    G = lambda a: cv2.GaussianBlur(a,(0,0),sigma)[m]
    mass = G(w)
    correction = G(w[...,None]*np.clip(ratio,-.65,.65))/(.025+mass[:,None])
    prediction = forecast.copy()
    prediction[m] = np.maximum(0.,np.exp(np.log(forecast[m]+8.)+correction)-8.)
    return prediction,dict(samples=float(w.sum()),sigma=sigma,log_variation=float(correction.std()),
                          median_mass=float(np.median(mass)))


def detail(m,obs,base):
    """Sample coherent residuals at native resolution, preserving empirical patch contrast."""
    visible = obs['trusted']
    p = np.where(visible[...,None], obs['exposed'], 0.)
    radius = edt(visible)
    step = max(2,int(np.floor(np.quantile(radius[visible],.82)/np.sqrt(2.))))
    assert step>=2 and int(visible.sum())>120 and not (visible&m).any()
    anchors = np.argwhere(radius>np.sqrt(2.)*step)
    assert len(anchors)>10
    sigma = max(2.,.12*obs['radius'])
    smooth = lambda x: cv2.GaussianBlur(x,(0,0),sigma)
    assert not p[~visible].any()
    weight = smooth(visible.astype(float))[visible]
    assert weight.min()>0.
    residual = np.zeros_like(p)
    residual[visible] = p[visible] - smooth(p)[visible]/weight[:,None]
    residual[visible] -= np.mean(residual[visible],axis=0)
    residual[visible] = np.clip(residual[visible],*np.quantile(residual[visible],[.002,.998],axis=0))
    rng = np.random.default_rng(1138)
    offsets = np.arange(-step,step+1)
    window = np.cos(.5*np.pi*offsets/step)
    window = (window[:,None]*window[None,:])[...,None]
    y,x = np.nonzero(m)
    result = np.zeros_like(p)
    energy = np.zeros((*m.shape,1))
    count = 0
    for u in range(y.min(),y.max()+step,step):
        for v in range(x.min(),x.max()+step,step):
            region = np.s_[u-step:u+step+1,v-step:v+step+1]
            if not m[region].any():
                continue
            a,b = anchors[rng.integers(0,len(anchors))]
            sample = np.s_[a-step:a+step+1,b-step:b+step+1]
            assert visible[sample].all() and m[region].shape==window.shape[:2]
            result[region] += window*residual[sample]
            energy[region] += window**2
            count += 1
    assert count>0 and np.max(abs(energy[m]-1.))<1.e-9
    v = result[m]-result[m].mean(axis=0)
    # A large inscribed patch favours smoother donor interiors. Restore measured fine detail energy.
    luminance = np.array([.2126,.7152,.0722])
    def energy_rms(im,mask):
        gray = im@luminance
        blur = lambda a: cv2.GaussianBlur(a,(0,0),1.5)
        high = gray[mask]-blur(gray*mask)[mask]/blur(mask.astype(float))[mask]
        return np.sqrt((high**2).mean())
    sample = np.zeros_like(p)
    sample[m] = v
    donor_rms = energy_rms(p,visible)
    synth_rms = energy_rms(sample,m)
    assert min(donor_rms,synth_rms)>1.e-6
    gain = np.clip(donor_rms/synth_rms,.5,2.)
    v *= gain
    # Preserve measured lightness excursions and suppress independent channel noise.
    achromatic = v@luminance
    v = .65*v+.35*achromatic[:,None]
    v *= smooth01((edt(m)[m]-1.)/(2.+.04*obs['radius']))[:,None]
    log_offset = np.log(np.maximum(8.,np.exp(base)+v))-base
    return log_offset,dict(step=step,patches=count,sigma=sigma,seed=1138,centres=len(anchors),
                  donor_std=float(residual[visible].std()),final_std=float(v.std()),
                  donor_fine_rms=float(donor_rms),synth_fine_rms=float(synth_rms),gain=float(gain))


def coarse(m,obs,base,micro):
    """Restore only missing variance at intermediate scales using the colour covariance of the support."""
    p, visible = obs['exposed'],obs['trusted']
    r = obs['radius']
    light = np.array([.2126,.7152,.0722])
    small,large = .075*r,.28*r
    def normalized(im,use,s):
        blur = lambda arr: cv2.GaussianBlur(arr,(0,0),s)
        mass = blur(use.astype(float))[use]
        assert mass.min()>0.
        return blur(im*use[...,None])[use]/mass[:,None]
    def band(im,use):
        return normalized(im,use,small)-normalized(im,use,large)
    reference = band(p,visible)
    prediction = np.zeros_like(p)
    prediction[m] = np.exp(base+micro)-8.
    estimated = band(prediction,m)@light
    source = reference@light
    available = float(np.var(source))
    present = float(np.var(estimated))
    direction = (source-source.mean())@reference/(len(source)*available)
    assert available>0. and np.isfinite(direction).all() and abs(direction@light-1.)<1.e-9
    # A zero-mean, correlated field only fills the measured deficit. Remove any affine trend.
    y,x = np.nonzero(m)
    extent = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    rng = np.random.default_rng(9341)
    noise = cv2.GaussianBlur(rng.standard_normal(m[extent].shape),(0,0),small)[m[extent]]
    taper = smooth01((edt(m)[m]-2.)/(.18*r))
    X = np.c_[np.ones(len(x)),(x-x.mean())/r,(y-y.mean())/r]
    trend = np.linalg.solve(X.T@(taper[:,None]*X),X.T@(taper*noise))
    z = (noise-X@trend)*taper
    z /= np.std(z)
    field = np.zeros_like(p)
    field[m] = z[:,None]*direction
    magnitude = float(np.std(band(field,m)@light))
    assert magnitude>0. and np.isfinite(magnitude)
    gain = min(np.sqrt(available), np.sqrt(max(0.,available-present))/magnitude)
    final = np.log(np.maximum(8.,prediction[m]+gain*field[m]+8.))
    return final,dict(seed=9341,reference_var=available,proposed_var=present,gain=float(gain),
                      response=magnitude,direction=direction.tolist(),sigmas=[small,large])


def contact_light(cam,data):
    """Estimate the broad reflected contact from an exterior collar outside the camera PSF."""
    m = cam['target']
    raw = data['light']
    gap = data['distance']
    R = data['radius']
    sigma = .14*R
    boundary = np.log(data['reference']+8.)
    use = (gap>2.*cam['psf']) & (gap<.30*R) & ~cam['region']
    assert not (use&m).any()
    w = use*(data['confidence']**.5)*np.exp(-gap/(.11*R))
    w /= 1.+np.square(data['raw_height']/(.85*data['h0']))
    blur = lambda im: cv2.GaussianBlur(im,(0,0),sigma)
    mass = blur(w)
    projected = blur(w[...,None]*np.log(raw+8.))
    mean = (projected+.004*boundary)/(mass+.004)[...,None]
    assert np.isfinite(mean).all() and not w[m].any()
    return mean, dict(physical_samples=float(w.sum()),sigma=sigma)


def anchor(cam, data, forecast):
    """Fit log exposure at a broad physical scale, then match the fixed optical boundary."""
    m = cam['target']
    b = data['reference']
    R = data['radius']
    y,x = np.nonzero(m)
    n = len(y)
    assert y.min()>=2 and x.min()>=2 and y.max()<478 and x.max()<638
    ids = np.full(m.shape,-1,np.int32)
    ids[y,x] = np.arange(n)
    diagonal = np.zeros(n)
    e = np.zeros((n,3))
    v = np.log(forecast[m]+8.)
    smooth,info = contact_light(cam,data)
    rc = []
    contact = []
    for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
        nb = ids[y+dy,x+dx]
        core = np.flatnonzero(nb>=0)
        rc.append((core,nb[core],-np.ones(len(core))))
        diagonal[core] += 1.
        edge = np.flatnonzero(nb<0)
        a,c = y[edge]+dy,x[edge]+dx
        sample = b[a,c]
        _, rel = reflectance(sample, data['color'])
        weight = rel**.25
        # Continue the slope only across samples that share the same reconstruction domain.
        valid = (~m[a+dy,c+dx]) & (cam['region'][a,c]==cam['region'][a+dy,c+dx])
        gradient = np.log(sample+8.)-np.log(b[a+dy,c+dx]+8.)
        slope = valid[:,None]*np.clip(gradient,-.10,.10)
        contact.append((edge,a,c,weight,slope))
        e[edge] += smooth[a,c]*weight[:,None]
        diagonal[edge] += weight
    i,j,k = [np.concatenate(cols) for cols in zip(*rc,strict=True)]
    L = coo_matrix((k,(i,j)),shape=(n,n)).tocsc()
    length = .30*R
    e += v/length**2
    A = L + diags(diagonal+1./length**2)
    z = spsolve(A,e)
    err = float(np.max(abs(A@z-e)))
    assert err<1.e-9 and z.shape==(n,3) and np.isfinite(z).all()
    # The fixed neighbours can contain both measured material and the old edge reconstruction.
    # Enforce continuity at their actual location over a short optical length only.
    e.fill(0.)
    for edge,a,c,weight,slope in contact:
        e[edge] += 5.*(np.log(b[a,c]+8.)+.55*slope-z[edge])*weight[:,None]
        diagonal[edge] += 4.*weight
    optical = 2.*float(cam['psf'])
    A = L + diags(diagonal+1./optical**2)
    correction = spsolve(A,e)
    err2 = float(np.max(abs(A@correction-e)))
    assert err2<1.e-9 and np.isfinite(correction).all()
    return z+correction,dict(residual=err,length=length,mean_log_shift=float(abs(z-v).mean()),
                         optical=optical,residual2=err2,short_log_shift=float(abs(correction).mean()),collar=info)


def shade(cam,obs,data,fields,prior):
    """Shade one static receiver for the specified angular field."""
    m,old = cam['target'],cam['clean']
    forecast,fit_record = fit(cam,data,fields)
    corrected,local = albedo(cam,data,forecast)
    base,contact = anchor(cam,data,corrected)
    micro,texture = detail(m,obs,base)
    composed,texture['coarse'] = coarse(m,obs,base,micro)
    gain,reliability = coverage(cam,data)
    proposed = np.exp(gain*composed+(1.-gain)*np.log(prior[m].astype(float)+8.))-8.
    assert proposed.shape==(int(m.sum()),3) and np.isfinite(proposed).all()
    new = old.copy()
    new[m] = np.clip(proposed,0.,255.).astype(np.float32)
    reliability['clipped_values'] = int(((proposed<0.)|(proposed>255.)).sum())
    return new,forecast,corrected,fit_record,local,contact,texture,reliability


def complete_ambient(cam, state, plate):
    """Return a new static receiver, measurements and diagnostic fields for a single photograph."""
    obs = observations(cam,state,plate)
    m,old = cam['target'],cam['clean']
    data = evidence(cam,state,obs)
    fields,geometry = angular(cam,state,data)
    prior,previous = complete_receiver(cam,state,plate)
    new,forecast,corrected,fit_record,local,contact,texture,reliability = shade(cam,obs,data,fields,prior)
    delta = float(abs(new[m]-old[m]).mean())
    gain = reliability['information_gain']
    movement = float(abs(new[m]-prior[m]).mean())
    assert np.isfinite(movement) and ((movement>0)==(gain>0)), (movement,gain)
    reliability['write_delta_l1'] = movement
    assert np.isfinite(new).all() and np.array_equal(old[~m],new[~m])
    if not (np.isfinite(delta) and delta>0):
        raise RuntimeError('no finite receiver change')
    stats = dict(geometry=geometry,fit=fit_record,contact=contact,texture=texture,color=data['color'].tolist(),
                 local=local, prior=previous, reliability=reliability,
                 height_W=data['h0'], radius=data['radius'],clipped_values=reliability['clipped_values'],
                 delta_l1=delta,changed=int(np.any(new!=old,axis=-1).sum()))
    maps = dict(visibility=fields[...,0],height=data['height']/data['h0'],confidence=data['confidence'],
                raw=forecast,field=fields,corrected=corrected)
    return new, stats, maps
