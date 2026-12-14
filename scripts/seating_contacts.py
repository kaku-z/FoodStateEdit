"""Can any one of the three numerical contacts be removed after reseating?

Deduplicate the contact sites and facet normals, exhibit 12-ray witnesses
and bound each site's normal load with dual planes valid for circular friction.
"""
from seating_diagnose import T, OUT, sys, np, load, read, save, sha, apply, unit, force_cone, MU, SCALE, linprog
from seating_evidence import primal
from foodstateedit.utensils.support_hull import boundary
from PIL import Image, ImageDraw, ImageFont


def load_bound(points, normal, C, outer, b, c):
    """Lower bound on c dot normal pressures, c in {e_i,-e_i}.

    The LP finds a dual plane. Re-evaluate its exact continuous circular
    friction support, lowering the budget multiplier enough for strict slack.
    """
    A, B = SCALE[:,None]*outer, SCALE*b
    obj = np.repeat(c,32)
    sol = linprog(obj, A_eq=A, b_eq=B, A_ub=np.ones((1,len(obj))), b_ub=[5.],
                  method='highs-ds', options=dict(threads=1, presolve=False,
                  primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    assert sol.success, sol.message
    y, a = sol.eqlin.marginals*SCALE, float(sol.ineqlin.marginals[0])
    err = max(float(np.max(abs(A @ sol.x - B))), -sol.x.min(), sol.x.sum()-5., a,
              abs(sol.fun - (y@b + 5.*a)), float((y @ outer + a - obj).max()))
    assert err < 1e-7
    d = y[:3] + np.cross(y[3:],points-C)
    h = (d*normal).sum(1) + MU*np.linalg.norm(np.cross(d,normal), axis=1)
    assert (h+a-c).max() < 1.e-7
    safe = min(0., a, float((c-h).min()))-1e-9
    assert (h+safe-c).max() < 0. and safe < 0.
    result = float(y@b + 5.*safe)
    assert np.isfinite(result) and abs(result-sol.fun) < 1.e-6
    return dict(objective=c.tolist(),lower_bound_mg=result,demand_dual=y.tolist(),
                budget_dual=safe, support=h.tolist(), residual=float(err))


def evaluate(label, evidence, sid):
    folder = OUT / label / (sid+'_spoon')
    proves = OUT / evidence / (sid+'_spoon')
    stamp = read(folder/'validated.json')
    proof = read(proves/'supplement.json')
    assert proof['motion_sha256'] == stamp['motion_sha256'] == sha(folder/'motion.npz')
    assert proof['mu'] == MU and proof['budget'] == 5.
    p = proof['tests']['numerical_touch_facets']
    assert p['unique_locations_1e8'] == 3 and p['h_W'] == 1.e-8 and not p['infeasible']
    raw = np.c_[p['points_W'], p['normals']]
    locs = np.unique(raw,axis=0)
    # Each actual position carries exactly one facet normal. No mixing at a crease.
    assert locs.shape == (3,6) and np.unique(locs[:,:3],axis=0).shape == (3,3)
    geom = read(folder/'geometry.json')
    C = np.array(geom['C_tool_W'])
    up = np.array(geom['vertical_in_tool'])
    # Orient projected long side horizontally, then label points left to right.
    delta = locs[None,:,:3]-locs[:,None,:3]
    delta -= (delta @ up)[:,:,None]*up
    edge = delta.reshape(-1,3)
    x = unit(edge[np.linalg.norm(edge,axis=1).argmax()])
    y = np.cross(up,x)
    Q = np.stack([x,y]).T
    locs = locs[np.argsort(locs[:,:3] @ x)]
    pts, normals = locs[:,:3], locs[:,3:]
    bary = np.linalg.solve(np.vstack([(pts @ Q).T,np.ones(3)]), np.r_[C@Q,1.])
    assert bary.min() > 0. and abs(bary.sum()-1.) < 1e-10
    inner = force_cone([(pts,normals)],C,MU,count=12)
    outer = force_cone([(pts,normals)],C,MU/np.cos(np.pi/32),count=32)
    assert inner.shape == (6,36) and outer.shape == (6,96)
    rows = []
    for idx,ref in enumerate(p['frames'],30):
        b = np.array(ref['demand'])
        trial = primal(inner,b,dict(ref,frame=idx))
        weight = np.zeros(36)
        weight[trial['active_columns']] = trial['coefficients']
        witness = weight.reshape(3,12).sum(1)
        pairs = [[load_bound(pts,normals,C,outer,b,sign*c) for sign in (1.,-1.)] for c in np.eye(3)]
        limits = np.array([[r[0]['lower_bound_mg'],-r[1]['lower_bound_mg']] for r in pairs])
        assert np.all(limits[:,0] <= witness+1e-8) and np.all(limits[:,1] >= witness-1e-8)
        rows.append(dict(frame=idx,demand=b.tolist(),witness=trial, loads_mg=witness.tolist(),
                         bounds_mg=limits.tolist(),dual=pairs))
    assert len(rows) == 35
    bands = np.array([r['bounds_mg'] for r in rows])
    limits = np.c_[bands[:,:,0].min(0),bands[:,:,1].max(0)]
    print('three-point check',sid,'minimum and maximum bounds mg',limits,
          'all three required',bool(limits[:,0].min() > 0.),flush=True)
    return dict(motion_sha256=stamp['motion_sha256'], C_tool_W=C.tolist(),normal_axis=up.tolist(),
                points_W=pts.tolist(), normals=normals.tolist(),projection=Q.tolist(),
                gravity_barycentric=bary.tolist(), bounds_mg=limits.tolist(), frames=rows,
                min_contact_bound_mg=float(limits[:,0].min()),all_three_required=bool(limits[:,0].min() > 0.),
                h_W=1.e-8, max_gap_W=p['max_gap_W'], mu=MU, budget_mg=5.,
                definition='Three exact overlay vertices after deduplication. Actual facet normals. '
                '12-ray numerical witnesses, circular-friction dual bounds. Independent extrema.')


def plot(run, results, out):
    w,h = 1500,1010
    img = Image.new('RGB',(2*w,2*h),'#F8F9F6')
    draw = ImageDraw.Draw(img)
    ink,sub,accent = '#143631','#496761','#006C53'
    def text(x,y,s,size=22,color=ink,center=False,bold=False,width=1408):
        font = ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',2*size)
        anchor = 'mm' if center else 'lm'
        a,b,c,d = draw.textbbox((2*x,2*y),s,font=font,anchor=anchor)
        assert 0 < a < c < 2*w and 0 < b < d < 2*h and c-a <= 2*width, s
        draw.text((2*x,2*y),s,font=font,fill=color,anchor=anchor)
    text(44,40,'FOODSTATEEDIT     /     单点重建    ·    勺托    /    补充检查',20,accent,bold=True)
    text(44,100,'两种食物重新落座后，各用三个支点就能平衡载荷',40,ink,bold=True)
    text(44,166,'只取间隙小于一亿分之一盘宽的网格接触点。图中沿盘面法线俯视第 30 帧，黑点表示质心投影，编号标出支点。',23,sub)
    data = []
    scale = np.inf
    bound = 0.
    for sid,title in [('s03','菠萝'),('s01','土豆角')]:
        frame = results[sid]
        src = T/'click/inputs'/sid
        folder = OUT/run/(sid+'_spoon')
        food, motion = load(src/'surface.npz'), load(folder/'motion.npz')
        W = float(load(src/'scene.npz')['W'])
        L = np.linalg.solve(motion['poses_camera'][30],motion['material_poses_camera'][30])
        xy = apply(L,food['underside_source'])/W @ np.array(frame['projection'])
        tips = np.array(frame['points_W']) @ np.array(frame['projection'])
        center = np.array(frame['C_tool_W']) @ np.array(frame['projection'])
        allxy = np.vstack([xy,tips,center])
        radius = np.ptp(allxy,axis=0)
        scale = min(scale,587./radius[0],252./radius[1])
        offset = (allxy.max(0)+allxy.min(0))*.5
        limits = np.array(frame['bounds_mg'])
        bound = max(bound,float(limits.max()))
        phi = read(folder/'seat.json')['change_deg']
        data.append((title,phi,food,xy-offset,tips-offset,center-offset,limits))
    full = np.ceil(bound*5.)/5.
    for i,(title,phi,food,xy,pts,center,limits) in enumerate(data):
        left = 42+719*i
        draw.rounded_rectangle((2*left,414,2*left+1394,1638),radius=26,fill='white',outline='#CBDDD6',width=3)
        text(left+24,248,title,28,accent,bold=True)
        text(left+425,248,f'落座转角  {phi:.3f}°',22,sub,width=248)
        def coord(x):
            return 2*(np.array([left+349.,437.])+x*scale)
        marks = coord(pts)
        draw.polygon([tuple(z) for z in marks],fill='#D6F0E5',outline=accent,width=4)
        contour = coord(xy)
        for a,b in boundary(food):
            draw.line([tuple(contour[a]),tuple(contour[b])],fill='#8EA19E',width=3)
        for idx,(x,y) in enumerate(marks,1):
            draw.ellipse((x-32,y-32,x+32,y+32),fill=accent,outline='white',width=4)
            text(x/2,y/2-1,str(idx),18,'white',True,True)
        x,y = coord(center)
        draw.ellipse((x-16,y-16,x+16,y+16),fill='#10201E',outline='white',width=4)
        text(left+24,614,'支点',18,sub)
        text(left+133,614,'法向力范围',18,sub)
        text(left+452,614,'下界与上界（mg）',18,sub)
        for j,(lo,hi) in enumerate(limits):
            assert lo >= -1.e-6 and lo < hi <= full
            y = 664+55*j
            text(left+42,y,str(j+1),22,accent,True,True)
            start = left+97
            end = left+404
            draw.line((2*start,2*y,2*end,2*y),fill='#DCE5E1',width=7)
            a,b = 2*(start+(end-start)*np.maximum(0.,[lo,hi])/full)
            draw.line((a,2*y,b,2*y),fill=accent,width=19)
            for x in (a,b):
                draw.ellipse((x-9,2*y-9,x+9,2*y+9),fill=accent)
            lower = max(0.,np.floor(lo*1000.)/1000.)
            upper = np.ceil(hi*1000.)/1000.
            text(left+455,y,f'{lower:.3f}  ～  {upper:.3f}',22,ink,bold=True,width=222)
    text(44,866,'按三角面法线计算。线段包住第 30–64 帧所有可行分配中各点的法向力，三个支点的端值不一定同时出现。',22,ink,bold=True)
    text(44,924,f'横向刻度从 0 到 {full:.1f} mg，mg 表示食物的重量。用连续摩擦锥求上下界，并用每点 12 条射线逐帧验证可行性。',21,sub)
    text(44,970,'估计盘宽取 0.25 米，摩擦系数为 0.4，总法向力不超过 5 mg。这是刚体模型的数值检查，未实测接触位置或承载力。',20,sub)
    img.resize((w,h),Image.Resampling.LANCZOS).save(out/'three_contacts.png')


if __name__ == '__main__':
    assert len(sys.argv) == 4 and all(arg.isalnum() for arg in sys.argv[1:])
    label, evidence, tag = sys.argv[1:]
    out = OUT/tag
    out.mkdir()
    results = {sid:evaluate(label,evidence,sid) for sid in ('s03','s01')}
    save(out/'three_contacts.json',results)
    plot(label,results,out)
