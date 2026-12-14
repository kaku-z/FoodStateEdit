# 错开两支筷尖后，土豆角能否稳定夹起

2026-12-14，单图开发样例 `potato_chopsticks`，单进程、单线程 CPU。规划输入限于 [cross/inputs/potato](../outputs/pickup_transfer_20261213/cross/inputs/potato/) 的两份 NPZ 和身份哈希。旧版 grid1 仅用于事后比较。没有读取独立测试集或生成模型输出。

**推荐使用 [motion_c 的 65 帧控制](../outputs/pickup_transfer_20261213/pinch_approach/motion_c/potato_chopsticks/)。** 峰值夹力从旧网格动作的 220.10 倍自重降至 4.17 倍，原上限为 5 倍。另一条历史同截面候选在 [FORCE_GRIP](FORCE_GRIP_20261213.md) 中的峰值为 11.92 倍。此前的不可行结论适用于那条固定的接触几何。

| 指标 | 历史 grid1 | 错位夹持 motion_b | 兼顾可见接触 motion_c |
| --- | ---: | ---: | ---: |
| 通过力与力矩预算的转移帧 | 0 / 35 | 35 / 35 | 35 / 35 |
| 峰值总法向力 / 自重 | 220.0972 | 4.5852 | 4.1727 |
| 作用点容差盒半边长 / W | 超预算 | 0.00114718 | 0.00090996 |
| 两侧筷尖标签均邻接食物的帧数 | 35 | 35 | 35 |
| 较弱侧邻接像素数，平均 / 最低 | 14.97 / 11 | 8.06 / 5 | 15.77 / 6 |
| 较弱侧可见接触长度，以筷尖直径计，平均 / 最低 | 1.507 / 1.121 | 0.737 / 0.534 | 1.483 / 0.683 |
| 较弱侧投影可容错位移，平均 / 最低，像素 | 0.771 / 0 | 0 / 0 | 2.329 / 0 |
| 相对 grid1 全 65 帧 RGB 平均绝对差，8 位 | 0 | 1.683804 | 1.628857 |

首帧三者完全相同。两组对比的原始数据见 [comparison_b](../outputs/pickup_transfer_20261213/pinch_approach/comparison_b/potato_chopsticks/comparison.json) 和 [comparison_c](../outputs/pickup_transfer_20261213/pinch_approach/comparison_c/potato_chopsticks/comparison.json)。`complete.json` 的 `mean_delta_l1` 按原生定义计算后 64 帧对本片首帧的平均绝对差，motion_c 为 1.634802。表中最后一项另外逐帧对齐两条视频计算。

屏幕指标按 640 × 480 分辨率计算。标签邻接数统计尖心周围两倍直径内与食物八邻接的可见筷子像素。投影余量沿两接触中心的连线向外平移单支筷子的诊断投影，每 0.5 像素一步，最高 6 像素。每帧取两侧较小值。motion_c 在 f54 至 f64 达到量程上限，在 f30 至 f47 的较弱侧余量仍为零，早期接触较薄。该指标没有修改视频。

motion_c 的两尖轴向错位为 0.02355 W，在假定盘宽 250 mm 下约 5.89 mm。入场初始俯仰修正 12.5°，最左投影 648.65 像素。压合 102 个样本的最大绝对间隙为 3.59 × 10⁻⁷ W。1,025 个全程邻物检查点的最小间隙为 0.002199 W，65 帧的筷子最小离盘间隙为 0.001071 W。转移时两轴在画面右边缘最小相隔 55.58 像素，体积最大相对误差 1.11 × 10⁻¹⁵。腕部总转角 62.22°，大于中间版的 28.02°。峰值夹力出现在 f33，作用点容差盒半边长在 f61 最小，约 0.227 mm，仍对接触位置敏感。数据见 [逐帧证书](../outputs/pickup_transfer_20261213/pinch_approach/motion_c/potato_chopsticks/com_margin.json)、[复算记录](../outputs/pickup_transfer_20261213/pinch_approach/motion_c/potato_chopsticks/verified.json) 和 [原生动作记录](../outputs/pickup_transfer_20261213/pinch_approach/motion_c/potato_chopsticks/complete.json)。

![motion_c 的原生控制预览](../outputs/pickup_transfer_20261213/pinch_approach/motion_c/potato_chopsticks/control.jpg)

上述结果依赖单图重建、均匀密度和离散接触模型，允许各帧重新分配接触载荷。没有测量实物摩擦或压力，也没有把屏幕接触指标当作观看者的自然度评分。

## 两支筷子分别求首次接触

原搜索把两尖放在同一轴向截面。新搜索保持原偏航、俯仰和滚转范围，让两根刚性锥杆的纵向位置和离盘高度分别变化。每尖相对实体质心垂足的纵向位置在 ±0.055 W 内，尖心高度在 0.010 至 0.045 W 内。这里 W 是盘宽。筷子坐标下的两尖轴向错位限制为 0.040 W，垂直于轴和握持方向的错位限制为 0.065 W。每根杆对原生 `jaw_model` 作刚体变换，保持长度、锥度和圆头，手柄侧保留原横向间距与抬高量，允许轴向滑动。开口取两尖中心的欧氏距离减去两个尖端半径，仍保留至少 0.027 W 行程。

固定候选姿态后，在盘面的纵向、横向、高度坐标中，令杆方向为 $(a,c,b)$，某表面样本相对于尖心的纵向和高度差为 $(u,z)$，绝对横坐标为 $y$。杆半径为 $r+kt$，$r=0.009$，$k=0.008$，$t$ 是沿杆的比例。与该点发生接触的尖心横坐标满足

$$
y_{\rm tip} = y-ct \pm \sqrt{(r+kt)^2-(u-at)^2-(z-bt)^2}.
$$

对两侧分别取最外端。根号内是关于 $t$ 的凹二次式，先解析求极值，再限制到 $[0,1]$。以更新的横向间距重新计算杆方向直到收敛。2、9、13 级表面依次筛选，最终一级有 51,878 个样本。密集筛选保留原法向一致性下限 0.70、尖端截面、离盘、右边缘和 10,522 个邻物柱的限制。粗排用点接触模型中的重力矩和切向力超额，最终仍由原生接触求解和六维力平衡决定。

进场先调用原生 `squeeze`。第一轮 `motion_a` 的两条转移都满足夹力，但高俯仰使握柄初始深度为负，保留拒绝记录。新进场绕工具横轴减少俯仰，修正量乘 $1-\operatorname{smooth}(t/9)$，仅在原时间 $t<9$ 生效。以 0.25° 为步长寻找使全部网格顶点留在镜头前的最小改变量，再用原生 `entry_window` 和 `shaft_obstacles.approach` 求进场窗口与避障。接触、压合和携带均不使用这段修正。

## 受力与屏幕接触

前三轮分别提出 32,768、4,096、4,096 组姿态。密集几何通过数为 8、344、568。分别精算 8、96、180 组，其中 0、13、165 组通过静态与压合筛选。接触带固定为 0.0005 W，摩擦系数 0.4，总法向力上限为自重的 5 倍，等体积压缩 8%。每点使用 12 条摩擦射线，按原 24 Hz 动力学计算 f30 至 f64 连续 35 帧的需求和力矩。没有偏移质心、修改目标网格或放宽预算。

第二轮使用原生撤离选点。第三轮沿用 `joint_camera` 的 65,536 个终点样本、工作空间和相机筛选，用接触法线朝向给候选排序。只在满足初步预算的原生 `wrist_lift.arcs` 上比较投影。六条入围路径全部重算 35 帧的完整线性规划与力矩余量。对合格路径，按两侧较弱的可见接触长度、投影可容错位移、握持运动代价和力学余量排序。最终调用原生 `grasp`、`check_path`、`along_path` 和 `emit`。控制文件和动作文件落盘后重新读取，复算载荷证书并检查首帧、变化量与哈希。

补做一轮较小扰动，检查是否有兼顾更强机械支撑和更清楚接触的方案。4,096 个候选中 1,082 个通过密集几何，精算 150 个，145 个通过静态筛选。8 条转移路径中，[p64 的一条路径](../outputs/pickup_transfer_20261213/pinch_approach/motion_d/potato_chopsticks/flights/p64_35206.json) 只需 3.75 倍自重，但较弱侧平均投影余量为 1.49 像素，未选它生成完整进场。[本轮选出的 motion_d](../outputs/pickup_transfer_20261213/pinch_approach/comparison_d/potato_chopsticks/comparison.json) 通过完整进场与 35 帧支撑，作用点容差增至 0.001168 W，但峰值回升到 4.22 倍自重，较弱侧平均投影余量降至 2.21 像素，最短可见接触降至 0.569 个直径。因此仍推荐 motion_c。

## 复现

从项目根目录运行，每次选用未占用的标签。每个步骤失败立即停止。

~~~powershell
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
py -3.13 -Bu scripts/pinch_approach.py potato "a_$tag" --level 15 --seed 1421 --quota 32
if ($LASTEXITCODE -ne 0) { throw 'global search' }
py -3.13 -Bu scripts/pinch_approach.py potato "b_$tag" --level 12 --seed 1436 --quota 96 --parent "a_$tag" --scale 0.9
if ($LASTEXITCODE -ne 0) { throw 'local search' }
py -3.13 -Bu scripts/pinch_approach.py potato "c_$tag" --level 12 --seed 1474 --quota 180 --parent "b_$tag" --scale 0.72
if ($LASTEXITCODE -ne 0) { throw 'second local search' }
py -3.13 -Bu scripts/pinch_approach_view.py potato "motion_$tag" --parent "c_$tag" --quota 4 --arcs 18 --verify 6
if ($LASTEXITCODE -ne 0) { throw 'visible motion' }
py -3.13 -Bu scripts/pinch_approach_compare.py potato "motion_$tag" "comparison_$tag"
if ($LASTEXITCODE -ne 0) { throw 'compare grid1' }
~~~

## 对应的 LTX-2.5 成片

三组用同一首帧、提示、种子 11、65 帧和 24 fps。原夹法在力学检查中超限，原视频仍列在对比中。第二组 motion_b、第三组 motion_c 均在规定摩擦和夹力预算内。第一次只把筷尖错开，虽能通过计算，在 f45–48 却能看到下筷离开块底的亮缝。第三组在这一段的下沿更接近筷尖，f46 上筷接触仍弱，土豆角随后转成狭长侧面，难以仅凭最后轮廓判断原来是哪一块。这些是 AI 观察。支撑解和看得出被夹住是两项不同要求。

[同帧对照](../outputs/pickup_transfer_20261213/parts/pinch/potato_chopsticks/strip.jpg) · [三段成片收据](../outputs/pickup_transfer_20261213/parts/pinch/data.json)

中间版可用 `py -3.13 -Bu scripts/pinch_approach_motion.py potato "intermediate_$tag" --parent "b_$tag" --quota 2` 复现。所有输出保存在 [pinch_approach](../outputs/pickup_transfer_20261213/pinch_approach/)。

补充轮复用第三轮搜索记录。

~~~powershell
py -3.13 -Bu scripts/pinch_approach.py potato "d_$tag" --level 12 --seed 1489 --quota 150 --parent "c_$tag" --scale 0.45
if ($LASTEXITCODE -ne 0) { throw 'additional local search' }
py -3.13 -Bu scripts/pinch_approach_view.py potato "alt_$tag" --parent "d_$tag" --quota 8 --arcs 18 --verify 8
if ($LASTEXITCODE -ne 0) { throw 'alternative motion' }
py -3.13 -Bu scripts/pinch_approach_compare.py potato "alt_$tag" "alt_comparison_$tag"
if ($LASTEXITCODE -ne 0) { throw 'compare alternative' }
~~~
