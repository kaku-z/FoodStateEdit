"""Plot exact support polygons on a common plate projection, independently of the videos."""
from seating_diagnose import T, OUT, np, sys, read, load, sha, apply, unit
from foodstateedit.utensils.support_hull import boundary
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull


def plot(label, dest):
    src = T / 'click/inputs/s03'
    prior = T / 'click/grid/s03_spoon'
    current = OUT / label / 's03_spoon'
    stamp = read(current/'validated.json')
    assert stamp['motion_sha256'] == sha(current/'motion.npz')
    old = OUT / 'audit1/s03_spoon'
    assert read(old/'source.json')['motion_sha256'] == sha(prior/'motion.npz')
    before, after = [read(current/('force_'+k+'.json')) for k in ('before','after')]
    assert before['infeasible'] == list(range(30,65)) and not after['infeasible']
    assert before == read(old/'force_before.json')
    V = load(src/'surface.npz')
    x = load(src/'scene.npz')
    W = float(x['W'])
    phi = read(current/'seat.json')['change_deg']
    dest.mkdir(parents=True)
    ink, sub, oldcolor, newcolor = '#133734', '#466560', '#A2421E', '#006C53'
    w, h = 1500, 1000
    im = Image.new('RGB', (2*w, 2*h), '#F8F9F6')
    draw = ImageDraw.Draw(im)

    def text(x, y, label, size=22, color=ink, bold=False, center=False, width=1410):
        font = ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc', 2*size)
        anchor = 'mm' if center else 'lm'
        xy = 2*x, 2*y
        a,b,c,d = draw.textbbox(xy, label, font=font, anchor=anchor)
        assert 0 < a < c < 2*w and 0 < b < d < 2*h and c-a < 2*width, label
        draw.text(xy, label, font=font, fill=color, anchor=anchor)

    text(43, 40, 'FOODSTATEEDIT     /     单点重建的菠萝    ·    勺托', 20, newcolor, True)
    text(43, 101, f'勺子落座位置不变，菠萝转动 {phi:.2f}° 后出现了新的支点', 39, ink, True)
    text(43, 164, '沿盘面法线俯视第 30 帧。灰线是菠萝底面轮廓，黑点是质心投影，彩色区域是接触候选在盘面投影上的凸包。', 23, sub)
    for i, (plan, data, color, tint) in enumerate(((prior,old,oldcolor,'#F7E3D9'), (current,current,newcolor,'#D6F0E5'))):
        left = 42 + 719*i
        center = left+349
        draw.rounded_rectangle((2*left,414,2*left+1394,1532), radius=25, fill='white', outline='#CADBD6', width=3)
        geometry = read(data/'geometry.json')
        m = load(plan/'motion.npz')
        P, M = m['poses_camera'][30], m['material_poses_camera'][30]
        if i == 0:
            common = P
        assert np.max(abs(common-P)) < 1e-9
        n = x['plate'][:3, 2] @ P[:3,:3]
        assert np.allclose(n, geometry['vertical_in_tool'])
        u = unit(np.cross([1.,0.,0.], -n))
        v = unit(np.cross(u, n))
        Q = np.stack([u, v]).T
        center3d = np.array(geometry['C_tool_W'])
        points = np.vstack([patch['points_W'] for patch in read(data/'contact_polygons.json')['patches']])
        hull = ConvexHull(points @ Q)
        signed = -float((hull.equations[:,:2] @ (center3d @ Q) + hull.equations[:,2]).max())
        assert abs(signed-geometry['overlay_gravity_margin_W']) < 1.e-10
        xy = apply(np.linalg.solve(P,M), V['underside_source']) / W
        def coord(p):
            uv = 2*(np.array([center,473]) + 3750*(p @ Q+[0.,.024]))
            assert np.max(abs(uv-[2*center,946]),axis=0).max() < 665
            assert uv[...,1].min() > 560 and uv[...,1].max() < 1350
            return uv
        title = '原落座姿态' if i == 0 else '调整后的落座姿态'
        text(left+24,249,title,26,color,True)
        text(left+380,249,f"支撑余量 {signed:+.5f} W",22,color,True,width=302)
        polygon = [tuple(z) for z in coord(points[hull.vertices])]
        draw.polygon(polygon,fill=tint,outline=color,width=5)
        footprint = coord(xy)
        for a,b in boundary(V):
            draw.line([tuple(footprint[a]),tuple(footprint[b])],fill='#8EA19E',width=4)
        for a,b in coord(points):
            draw.ellipse((a-5,b-5,a+5,b+5),fill=color)
        a,b = coord(center3d)
        draw.ellipse((a-13,b-13,a+13,b+13),fill='#10201E',outline='white',width=4)
        draw.line((2*left+50,1364,2*left+200,1364),fill=sub,width=4)
        text(left+110,681,'0.02 W',17,sub)
        mark = '35 帧的受力要求均在接触锥外' if i==0 else '35 帧的受力要求均在预算内'
        text(center,722,mark,25,color,True,True,650)
    text(43,818,f"调整后，所需法向力峰值为 {after['peak_required_normal_mg']:.3f} mg，质心作用线允许偏移的最小半宽为 {after['radius_W']:.5f} W。",25,ink,True)
    text(43,882,'两组均使用 0.0005 W 的勺面接触带、0.4 的摩擦系数和 5 mg 的总法向力预算。W 为估计盘宽，mg 表示食物重力。',21,sub)
    text(43,937,'俯视图只解释支点分布。受力判定另按每帧所需的三维力和力矩求解，未用真人或实物测量验证。',21,sub)
    im.resize((w,h),Image.Resampling.LANCZOS).save(dest/'seating_force.png')

    # Show the separate reason for changing the potato trajectory. Only sampled
    # gaps are plotted. A newly overlapping column can cause an abrupt change.
    im = Image.new('RGB', (2*w, 2*h), '#F8F9F6')
    draw = ImageDraw.Draw(im)
    folder = OUT / label / 's01_spoon'
    assert read(folder/'validated.json')['motion_sha256'] == sha(folder/'motion.npz')
    prior, final = [read(folder/f) for f in ('initial_withdraw.json','withdraw.json')]
    assert prior['goal'] == final['goal'] and prior['offsets'] != final['offsets']
    text(43, 40, 'FOODSTATEEDIT     /     单点重建的土豆角    ·    勺托', 20, newcolor, True)
    text(43, 104, '土豆角能托住，勺碗仍可能碰到邻食', 41, ink, True)
    text(43, 166, '保持落座与抬升终点不变，让抬高动作先于横移和转动。每个点是勺面与邻食占据柱在同一时刻的最小垂向间隙。', 23, sub)
    text(44, 235, '间隙（按估计盘宽 W 计）', 23, ink, True)
    x0, x1, y0, y1 = 141, 1432, 284, 765
    def pos(t, z):
        return np.array([x0+(x1-x0)*(t-30.)/12., y0+(y1-y0)*(.12-z)/.16])
    draw.rectangle((2*x0,2*y0,2*x1,2*y1),fill='white')
    draw.rectangle((2*x0,2*pos(30,0)[1],2*x1,2*y1),fill='#F9EDE7')
    for z in np.arange(-4,13,2) / 100.:
        y = pos(30,z)[1]
        draw.line((2*x0,2*y,2*x1,2*y),fill='#627774' if z==0. else '#D9E2DE',width=3 if z==0 else 2)
        text(78, y, f'{z:.2f}', 20, sub, False, True, 105)
    for t in range(30,43):
        a = pos(t,0.)[0]
        draw.line((2*a,2*y1,2*a,2*y1+12),fill=sub,width=3)
        text(a,800, f'{t}',21,sub,False,True,62)
    for i, (files,color,title) in enumerate([(['lift_initial.json'],oldcolor,'原路径'),
                                            (['full_sweep.json','lift_close_approach.json'],newcolor,'调整后')]):
        pts = []
        for file in files:
            data = read(folder/file)
            assert data['fields'][0] == 'spoon_neighbour_W'
            for t, row in zip(data['t12'], data['samples'], strict=True):
                if 15. <= t <= 21.:
                    assert row[0] is not None and -.04 < row[0] < .12
                    pts.append((2*t, row[0]))
        assert len(pts) >= 193
        for t,z in pts:
            a,b = 2*pos(t,z)
            draw.ellipse((a-5,b-5,a+5,b+5),fill=color)
        t,z = min(pts, key=lambda pair: pair[1])
        a,b = 2*pos(t,z)
        draw.ellipse((a-14,b-14,a+14,b+14),fill=color,outline='white',width=3)
        text(637+408*i,235,f'{title}最小值  {z:+.5f} W',23,color,True,width=397)
    text(44,857,'横轴为 24 fps 的帧号，图中放大了开始抬升的半秒。浅红区域表示与邻食柱重叠。新进入勺面投影的柱会使间隙突变。',21,sub)
    text(44,916,f"加密复核后的最小间隙仅略高于 0.0005 W。原路径的三阶差分代价为 {prior['jerk']:.1f}，调整后增至 {final['jerk']:.1f}。",23,ink,True)
    text(44,964,'间隙根据单目深度和离散采样估计。该对照不能证明真实运动中一定避开了邻食。',20,sub)
    im.resize((w,h), Image.Resampling.LANCZOS).save(dest/'spoon_clearance.png')


if __name__ == '__main__':
    assert len(sys.argv)==3 and all(a.isalnum() for a in sys.argv[1:])
    plot(sys.argv[1], OUT/sys.argv[2])
