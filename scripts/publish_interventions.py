"""Produce the offline player, embedding observations separately from measured values."""
from intervention_cases import DEST,read,save,Path,json,sys

COPY={
 'contact':dict(title='01　夹点与承托',start=1,
    intro='先在三维里重算筷尖夹点或勺面支撑，再在第三列调整转角。数值是接触模型估计的峰值法向合力，除以食物重量。菠萝最能说明受力可行性和观感的差距。',
    remark='相同照片分割下逐组对比。筷夹采用原场景，勺托采用单点分割场景。摩擦系数 0.4，总法向力上限为食物重量的 5 倍。'),
 'shape':dict(title='02　背面与原位置',start=4,
    intro='第二、三列分别从第一列出发。第二列只收弯看不见的食物背面，第三列只改变移开后露出的底图。三列使用相同的取食时序和餐具位姿。下方可打开控制图。',
    remark='接缝读数取 f48–64，计算边界两侧颜色差超出邻域梯度的部分，按 8 位 RGB 计。真实邻食边界也有颜色差，数值低不能证明底图正确。'),
 'more':dict(title='03　另外两张照片',start=0,
    intro='两张既往开发照片，各试三种餐具。第一次只有炖牛肉叉取能构建完整控制。其余条目保留失败原因，后续修正另列。只给照片一列同样加载布局适配器，未输入布局视频。',
    remark='本轮只更换两张开发照片，未使用独立测试集。局部窗口跟随规划位置，规划未完成的请求可用完整画面查看模型自发的取食动作。'),
 'timing':dict(title='04　抬起节奏',start=0,
    intro='原计划 f30 起步，后两列从三维夹持姿势已经固定的 f28 起步。第二列在 f60 回到原终点，第三列按连续轨迹计算加速度的变化，把减速延长至 f64。三列使用同一条三维抬起路线。可对照 f28、f33 和 f42。',
    remark='这里显示的进度来自几何计划。短窗位移以 f28 为起点，取 f42 的屏幕位移为 100%。实拍中仅 5 条记录可估计这个量。成片可能自己提前或延后。'),
 'view':dict(title='05　错开邻食',start=0,
    intro='把末段目标移出与它颜色相近的背景，同时转动餐具和食物以维持原观察方向。观察离盘后食物有没有与旁边的同色块连成一片。',
    remark='相似背景干扰是控制图的几何与颜色估计，位移按 640 × 480 计算。11 个计划中有 3 个达到了修改条件。'),
 'extend':dict(title='06　补充场景再试',start=0,
    intro='炖牛肉测试收弯背面的幅度能否随支撑条件调整。炸鸡在已有进场修正上试新的转角。每行只看同一张照片的两种方案。',
    remark='两张照片都已用于开发。对照组已有前置修改，初次规划的结果和拒绝记录保存在第 03 页。'),
 'transfer':dict(title='07　换场景和餐具',start=0,
    intro='把第 04 页的时间曲线用于两个勺托及另两张叉取照片。两组勺托直接采用，两个叉取按路径各自的平顺预算微调。这四条路径没有参与速度拟合。滑入、夹持位置、抬升曲线和最终姿态各自保持原样。',
    remark='土豆和菠萝来自单点选择后重建的场景，勺子滑动到坐稳后再切换。其余两张也是历史开发照片，炸鸡叉取已修正进场和转角。起步改为 f28，收尾延长到 f64。急动度比值指质心与握持点两个比值的最大值。'),
 'relief':dict(title='08　转角与立体线索',start=2,
    intro='保留原来转角的动作更容易看出表面起伏。多转向相机，又能少看见由单图猜出的侧面。右列求出两种收益相同的转角。可以在菠萝和香肠上观察移开叉子后可见的侧面。',
    remark='两项读数来自三维规划，单位为 640 × 480 控制图的像素。第一项越小，假设两种厚度时表面投影的分离越少。第二项越大，起伏表面与平面投影的差别越明显。二者均不等于人感知的立体感。'),
 'ambient':dict(title='09　原处的光影',start=-1,
    intro='比较三种底图。六张照片有两张的后两种控制完全相同，西兰花与菠萝没有重复生成，可在第 02 页查看。餐具和负载共用同一套网格与位姿。选择局部放大会停在原位置，可以看到 f30 后食物让出的空间。重点看香肠的盘面与酱汁鸡肉。',
    remark='f48–64 在固定边界上比较色差，减去两侧的局部颜色变化。正值较大说明交界比较突兀。食物之间本身可能有边界，不用这个量判定露出了正确的材料。'),
 'source_vace':dict(title='10　换模型看原处',start=0,
    intro='这两处瑕疵在上一轮 VACE 上很显眼。用同样的轨迹、首帧、模型、文字及种子，仅改变暴露出来的底图。局部放大固定在原来放食物的地方。',
    remark='只比较这两张开发照片的原片。LTX-2.5 在第 09 页，VACE 不再生成中间一列。底图来自单图补全，实际被遮住的内容没有实拍真值。'),
 'pinch':dict(title='11　土豆角夹得稳吗？',start=0,
    intro='两根筷子伸入的距离不同，可以避开土豆角两边不对称的斜面。第二组先找到能平衡的夹点，第三组继续扩大较弱一侧的投影接触。看 f28 附近的两根筷尖，再看被夹住的土豆怎样离盘。',
    remark='在摩擦系数 0.4、法向力预算为自重 5 倍的模型下计算。约束只用于三维计划。第三组仍有一段投影容错为零。这一项单独展示，未计入十组联合对照。')}
COPY.update({
 'selection':dict(title='12　SAM3 先选哪一块',start=0,
    intro='同一张照片、同一个落点。第一列只按点击分数选，第二列结合通用词 food 的分割结果，再用同一规划器重新求接触与抬升。第三列沿用第二列的选区，联合改变转向、起步和原处补全。先在原处看右侧焦边，再跟着叉头看带走的部分。',
    remark='新增区是第二列新增且与历史开发轮廓重合的像素。可见点按初始照片内部的 1,552 个三维点计算。这个数字只说明计划在相机里能看到多少，视频是否画对要另外看。'),
 'floor':dict(title='13　两侧筷尖的余量',start=0,
    intro='两根筷尖需要在画面里都能靠住食物。先找受力可行的夹点，再比较从接触到停稳较弱的一侧能容许多大偏移。看 f30 附近有没有悬空，抬起时筷尖有没有穿过花冠或果块。',
    remark='正余量表示对接触区做 0.5 像素探测后仍有投影重叠。数值来自 f30–64 的控制几何，土豆角最初 14 帧仍有一侧没有正余量。'),
 'band':dict(title='14　食物纹理的明暗',start=0,
    intro='餐具、运动、遮挡标签和原处补全保持不变。只在原照片的可信表面内提高局部明暗对比，检验能否补偿视频生成时的模糊。看菠萝的亮暗分界、土豆焦边和西兰花花粒。',
    remark='补偿在输入三维渲染时计算。计算假设额外模糊来自邻近像素混合，对端到端生成未必成立。两列都直接展示解码视频。'),
 'glint':dict(title='15　勺面反映了什么',start=0,
    intro='食物、勺子的轨迹和轮廓完全相同。右列逐条计算从金属表面反射出去的光线先遇到食物、器具还是环境。对照高光会不会跟着勺子改变、勺碗会不会显得偏暗。',
    remark='射线命中率统计的是输入控制，不能据此认定成片的高光正确。两把叉的抽样控制未见明确改善，保留在记录里，没有投入视频生成。'),
 'skewer':dict(title='16　避开辨认标志',start=0,
    intro='保持食物在每一帧的位置、转角和形状不变，只重选叉子如何靠近与刺入。重点比较食物上的焦斑或切面是否更清楚，叉齿是否看起来仍能托住食物。',
    remark='六组叉取中三组满足几何约束和遮挡改善条件。其余三组分别受画框与遮挡、邻食碰撞、过早接触限制。这里只播放三组完成的配对。')})
FAIL={
 's07_chopsticks':'筷子靠近时找不到避开邻食的候选姿势。',
 's08_chopsticks':'候选夹点无法在既定预算下平衡食物。',
 's08_fork':'叉子进画初段有预期可见帧未出现，渲染中断。',
 's07_spoon':'整块炖牛肉投影超出勺口。初始筛选没有可用的落座位置。',
 's08_spoon':'整块炸鸡超出勺口。允许悬出勺缘后仍需解决取出时的碰撞。'}


def load_group(key):
    path=DEST/key
    rows=read(path/'data.json')
    notes=read(path/'notes.json')
    assert set(notes)=={r['key'] for r in rows}
    for r in rows:
        r['observation']=notes[r['key']]
        if key=='contact':
            r['info']=[]
            for i,s in enumerate(r['forces']):
                score='无受力平衡解' if s['peak'] is None else f"峰值 {s['peak']:.2f} 倍重量"
                state=f"{len(s['infeasible'])} / 35 帧不可行" if s['infeasible'] else "35 帧均在预算内"
                r['info'].append(score+' · '+state)
        if key=='shape':
            r['info']=[]
            for tag,prefix in zip(['ray','shell','bed'],['原厚度估计',f"体积估计为原来的 {r['volume']:.1%}",'只重建已露出的部分'],strict=True):
                v=r['seam']['ltx'][tag]['mean'][2]
                r['info'].append(f'{prefix} · 接缝 {v:+.2f}')
        if key=='more':
            info={'只给照片':'首帧 + 对应餐具的同一段文字','原动作':'单点指定炖牛肉，自动规划','调整转角':'沿相同抬起路线减少背面露出','另做修正':'首次失败后单独修改的规划版本'}
            r['info']=[info[label] for label in r['labels']]
            if not r['first_success']:
                r['failure']=FAIL[r['key']]
    return dict(COPY[key],rows=rows)


if __name__=='__main__':
    assert __debug__
    dst=DEST/sys.argv[1]
    assert not dst.exists() and dst.suffix=='.html'
    bank={k:load_group(k) for k in sys.argv[2:]}
    template=Path(__file__).with_name('intervention_template.html').read_text(encoding='utf-8')
    assert template.count('/*RESULTS*/')==1 and bank
    with dst.open('x',encoding='utf-8') as f:
        f.write(template.replace('/*RESULTS*/',json.dumps(bank,ensure_ascii=False,allow_nan=False)))
    print(dst,sum(len(t['clips']) for r in bank.values() for t in r['rows']))
