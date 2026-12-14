# 以双筷逐帧余量选择夹持和转腕

2026-12-14 · 三张 `cross` 开发照片 · 仅 CPU 控制与几何测量

三个案例均采用 [motion_smooth](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/) 中的 65 帧、640 × 480、24 Hz 控制。土豆角的两组对照来自 `pinch_approach`，另两张的对照来自 `force_grip`。所有表中屏幕指标均从动作或标签面重新计算。每个采用目录的 `complete.json` 包含原生工具类型、体积误差、控制哈希和平均像素变化，`changes.json` 包含同图同选区的哈希与逐帧对照。

| 开发图 | 旧对照 | 本次控制 | 弱侧余量为零的区间 |
|---|---|---|---|
| 土豆角 | [B](../outputs/pickup_transfer_20261213/pinch_approach/motion_b/potato_chopsticks/) 与 [C](../outputs/pickup_transfer_20261213/pinch_approach/motion_c/potato_chopsticks/) | [新控制](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/potato_chopsticks/control.npz) | B 为 f30–64，C 为 f30–47，新解为 f30–43 |
| 菠萝 | [原控制](../outputs/pickup_transfer_20261213/force_grip/motion_b/pineapple_chopsticks/) | [新控制](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/pineapple_chopsticks/control.npz) | 原版为 f47–52，新解无 |
| 西兰花 | [原控制](../outputs/pickup_transfer_20261213/force_grip/motion_b/broccoli_chopsticks/) | [新控制](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/broccoli_chopsticks/control.npz) | 原版为 f30–64，新解无 |

## 土豆角

[控制与动作](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/potato_chopsticks/) · [按同一程序重测 B、C 与新解](../outputs/pickup_transfer_20261213/pinch_floor1/comparison/potato_chopsticks/summary.json) · [逐帧 RGB 差值](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/potato_chopsticks/changes.json) · [原生标签面与哈希](../outputs/pickup_transfer_20261213/pinch_floor1/delivery/potato_chopsticks/receipt.json)

| 指标 | B | C | 新解 |
|---|---:|---:|---:|
| f30–64 双侧余量均为正的帧数 | 0 | 17 | 21 |
| f30–47 同时为正的帧数 | 0 | 0 | 4 |
| 上筷 / 下筷分别为正的帧数 | 0 / 28 | 21 / 28 | 21 / 35 |
| 弱侧余量均值 / 第一四分位数，px | 0 / 0 | 2.329 / 0 | 2.100 / 0 |
| f45–48 弱侧最小余量，px | 0 | 0 | 2.5 |
| f54–64 弱侧最小余量，px | 0 | 6 | 4 |
| f54–64 照片面最小可见面积比 | 63.58% | 37.07% | 62.10% |
| f30–64 轮廓最小短轴比 | 92.41% | 84.63% | 94.17% |
| 全程最短可见接触 / 筷尖直径 | 0.534 | 0.683 | 0.641 |
| 峰值所需总法向力 / 自重 | 4.585 | 4.173 | 3.918 |
| 等效作用点偏移盒半边长 / W | 0.001147 | 0.000910 | 0.001321 |
| 转角，度 | 28.02 | 62.22 | 23.64 |
| 24 Hz 峰值转速，rad/s | 0.757 | 1.681 | 1.088 |
| 24 Hz 转移筷尖峰值步长，px | 6.20 | 6.13 | 4.88 |
| 24 Hz 转移筷尖最大二阶差分，px | 0.666 | 0.677 | 0.523 |
| 手腕峰值加速度，W/s² | 1.160 | 1.208 | 1.806 |
| 61 点归一化加加速度代价 | 100.39 | 174.78 | 347.61 |

新解的下筷在整个转移期都有余量，上筷从 f44 持续到 f64。f45–48 上、下筷各帧余量依次为 (3, 2.5)、(3.5, 3)、(4, 3)、(5, 3) px。仍有 14 帧的上筷余量为零，全段的最小值和第一四分位数仍为零。对比 C，末段最大重叠和最短可见接触有所降低，照片面的露出范围增加。新解的屏幕移动更平顺，三维手腕峰值加速度和加加速度代价有所增加。快速起手的试验版本只留作诊断。

首帧图像和目标选区与 B、C 均逐像素相同。f1–64 全部有实际变化，8 位整段 RGB 平均绝对差对 B 为 1.338112，对 C 为 1.042494。新控制相对自身首帧的 f1–64 平均差为 1.466945。首个工具标签出现在 f2，抓取绑定恰在 f30–64 触发 35 次。最差力学帧为 f36，最小离盘和邻物间距分别为 0.001067 W 与 0.001739 W。体积相对误差为 1.11 × 10⁻¹⁵。

### 为何早期上筷仍无余量

f30 已由刚性夹位和原生压合终点决定，后续腕部曲线无法增加这一帧的余量。全局 262,144 组低差异提案和分支邻域搜索共精算 1,442 个夹位，其中 159 个满足静态支撑与压合净空。它们的上筷接触法向与局部视线的内积介于约 0.047 和 0.095，投影接近相切。另有 83 个夹位双侧余量均为正，最高静态容量只有 0.01566，远低于所需的 0.2。即使只要求上筷余量为正，本次最高也仅为 0.197735。这里的统计来自 `broad_a`、`fixed_a` 至 `fixed_d` 和 `moving_a` 的逐候选记录。有限搜索没有证明全部连续构型不可行。

## 菠萝

[控制与动作](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/pineapple_chopsticks/) · [同口径重测](../outputs/pickup_transfer_20261213/pinch_floor1/comparison/pineapple_chopsticks/summary.json) · [原生标签面与哈希](../outputs/pickup_transfer_20261213/pinch_floor1/delivery/pineapple_chopsticks/receipt.json)

| 指标 | force_grip/motion_b | 新解 |
|---|---:|---:|
| f30–64 双侧余量均为正的帧数 | 29 | 35 |
| 全段弱侧最小值 / 第一四分位数，px | 0 / 0.5 | 3 / 3.25 |
| f45–48 弱侧最小余量，px | 0 | 3.5 |
| f57 上筷 / 下筷余量，px | 1 / 6 | 4.5 / 4 |
| f54–64 弱侧最小余量，px | 0.5 | 4 |
| 全段照片面最小可见面积比 | 59.15% | 82.38% |
| 全程最短可见接触 / 筷尖直径 | 0.288 | 2.214 |
| 全段平均夹持线偏心量 | 0.054 | 0.019 |
| 峰值所需总法向力 / 自重 | 3.694 | 3.881 |
| 等效作用点偏移盒半边长 / W | 0.000852 | 0.000686 |
| 转角，度 | 40.31 | 14.87 |
| 转移筷尖峰值步长，px | 7.62 | 6.70 |
| 61 点归一化加加速度代价 | 109.51 | 81.64 |

首帧图像与选区完全相同，f1–64 每帧均有变化，整段 RGB 平均绝对差为 1.200190。新控制相对于自身首帧的 f1–64 平均差为 1.792813，f2 首次出现工具标签。35 帧均满足力学条件，最差帧为 f34，力学容限小于原版。f57 的上筷接触处，半径 16 px 内与食物四邻接的工具标签像素由 8 增至 21，下筷由 26 变为 17。该测量只检验实际控制中的局部标签接触。

## 西兰花

[控制与动作](../outputs/pickup_transfer_20261213/pinch_floor1/motion_smooth/broccoli_chopsticks/) · [同口径重测](../outputs/pickup_transfer_20261213/pinch_floor1/comparison/broccoli_chopsticks/summary.json) · [原生标签面与哈希](../outputs/pickup_transfer_20261213/pinch_floor1/delivery/broccoli_chopsticks/receipt.json)

| 指标 | force_grip/motion_b | 新解 |
|---|---:|---:|
| f30–64 双侧余量均为正的帧数 | 0 | 35 |
| 全段弱侧最小值 / 第一四分位数，px | 0 / 0 | 0.5 / 0.75 |
| f45–48 弱侧最小余量，px | 0 | 5 |
| f57 上筷 / 下筷余量，px | 0 / 6 | 6 / 6 |
| f54–64 弱侧最小余量，px | 0 | 6 |
| 全段照片面最小可见面积比 | 77.37% | 73.51% |
| 全段轮廓最小短轴比 | 92.66% | 101.00% |
| 全程最短可见接触 / 筷尖直径 | 0.594 | 1.343 |
| 全段平均夹持中点偏心量 | 0.225 | 0.173 |
| 全段平均夹持线偏心量 | 0.012 | 0.021 |
| f57 夹持中点偏心量 | 0.241 | 0.146 |
| 峰值所需总法向力 / 自重 | 2.702 | 3.004 |
| 等效作用点偏移盒半边长 / W | 0.010755 | 0.007181 |
| 转角，度 | 21.43 | 52.28 |
| 峰值转速，rad/s | 0.579 | 1.397 |
| 进场筷尖峰值步长，px | 50.27 | 50.34 |
| 转移筷尖峰值步长，px | 11.63 | 8.75 |
| 61 点归一化加加速度代价 | 158.75 | 161.48 |

最初 f30–38 的弱侧余量仅为 0.5 px，f46 起两侧都达到量表上限 6 px。轮廓短轴增加，照片面可见面积比原版少约 3.86 个百分点。转角较大，峰值载荷上升，仍在给定夹力预算内。

夹持中点整体更靠近质心投影，夹持线本身的平均垂直偏差略有增加。闭合时中点偏心量仅由 0.208 降至 0.202，改善主要发生在转移末段。首帧与选区完全相同，f1–64 每帧均有变化，整段 RGB 平均绝对差为 4.668673。新控制相对自身首帧的 f1–64 平均差为 3.676530，f1 首次出现工具标签。最差受力帧为 f35，体积相对误差为 9.99 × 10⁻¹⁶。

在接触处按四邻接计数，f57 的上筷从 5 个工具标签像素增至 28 个，下筷由 29 个变为 19 个。原版和新解的两筷均在全部 35 帧存在局部邻接。只计算有无相邻像素，会遗漏原版上筷投影无法承受 0.5 px 位移的问题。

## 共同方法

盘宽 W 按 0.25 m 计算。保持原相机、选区、网格、密度假设、8% 等体积压合、0.0005 W 受力接触带、0.4 摩擦系数和 5 倍自重总法向力上限。每根筷子单独求轴向位置和离盘高度，沿用[错位双筷](PINCH_APPROACH_20261214.md)的开口、锥度、法向、握持和入场条件。对实际 f30–64 计算平移、转动惯性和完整的力矩平衡，逐帧复核等效作用点偏移盒八个角。任何一帧载荷不可行、余量盒退化或进场穿模都会拒绝该解。

投影余量沿用 [apparent_contact.tolerance](../foodstateedit/utensils/apparent_contact.py)。每帧在两处真实接触中心周围按双倍分辨率栅格化，把各自的诊断投影沿夹持线向外平移 0 至 6 px，步长 0.5 px。从零开始，交叠面积连续不少于 1 px² 的最大位移就是该侧余量。取每帧两侧较小值，按全段与早、中、末三个时间窗分别报告。零余量只表示不能耐受规定的投影误差。接触长度另用原生深度遮挡下的相邻边界长度除以当地筷尖直径表示。

设两接触中心投影为 \(c_{0t},c_{1t}\)，\(e_t=(c_{1t}-c_{0t})/\|c_{1t}-c_{0t}\|\)。\(F_t\) 和 \(J_{jt}\) 是食物与第 \(j\) 根筷子的投影指示函数，\(j\in\{0,1\}\)。在原图像素坐标下，\(D_{jt}\) 是以 \(c_{jt}\) 为圆心、半径 16 px 的半像素采样网格，\(\widetilde J\) 表示双线性插值，\(S=\{0,0.5,\ldots,6\}\)。令

$$
A_{jt}(d)=\tfrac14\sum_{p\in D_{jt}} F_t(p)\,\widetilde J_{jt}\big(p-(2j-1)d e_t\big),
\qquad
r_{jt}=\max\big(\{0\}\cup\{d\in S\mid\min_{s\in S,\ s\leq d} A_{jt}(s)\geq1\}\big).
$$

弱侧余量为 \(r_t=\min(r_{0t},r_{1t})\)，双侧为正的帧数为 \(\sum_t\mathbf1[r_t>0]\)。6 px 是量表上限。这个试移只用于测量，输出动作不做相应平移。额外的四邻接计数直接读取控制文件中未试移的工具标签，在同样半径内按较近的筷轴归属。标签邻接与可容忍投影误差是不同量。

照片面可见面积只计原图确实观测到、没有被工具或补全面遮挡的三角面像素。轮廓短轴为物体完整投影像素协方差矩阵较小特征值的平方根。面积乘物体中心深度平方，短轴乘深度，各自除以未压缩物体原视图的相应值。对全部 35 帧分别要求面积比至少 0.60、短轴比至少 0.85、短长轴比相对值至少 0.75。夹持线偏心量是物体质心投影到两接触中心连线的垂距，中点偏心量是质心投影到两接触中心投影中点的欧氏距离。两者均除以该帧两接触点投影距离的一半。

### 转腕和轨迹

以 R 表示工具朝向，X 表示压缩物体中心，v 是 X 的单位向量，u = Rᵀv 是工具坐标内的视线。以 S(a,b) 表示把 a 送到 b 的最短旋转。把 u₀ 送到 u₁ 的旋转向量记为 q，φ 为剩余的终点滚转角。用旋转向量指数映射构造

```text
w = s q + (g − s) [a q + b (u₀ × q)]
R = Exp([s φ + c (g − s)] v) S(v₀, v) R₀ Exp(−w)
```

s 为五次平滑时间函数，g 为端点速度和加速度为零的单调五次样条。在指定时刻要求 g 至少到达 0.88，最小化其三阶导数平方积分。对每个分段用三点 Gauss–Legendre 积分精确计算四次被积多项式。a、b 控制提前转向的大小与方向，c 调整滚转。质心升高和退让沿用原生五次曲线与 1/3 时间处的抬升约束。用视线、手腕和质心的加加速度近似求解滚转，再以完整非线性轨迹复算。取 61 点的代价为手腕、质心、旋转向量各自归一化时间三阶差分平方范数的均值加权和，权重分别为 1、0.5、0.06。提交版要求代价不超过 500，峰值角速度不超过 1.7 rad/s。

[检查程序](../scripts/pinch_floor_bind.py)进行 545 点净空与可达性复核、原生压合和入场、相机边界、逐帧接触、支撑和渲染。实际控制落盘后按 [统一报告程序](../scripts/pinch_floor_report.py)重新读取，复核 f0、载荷触发、两侧余量、相机运动与实际像素差。所有指标描述这三张开发图的几何控制，生成视频中的高光、阴影和模型偏移仍需另外检查。

## 执行记录与复现

在项目根目录使用启用断言的 `py -3.13 -Bu`。每一步只写未占用的标签，出错即停。各次 `settings.json` 记录参数、输入哈希与当时目录中的源文件摘要。下表给出本次运行的标签。重复运行可以为每一阶段另取新标签，后续步骤使用对应的输入标签。

| 阶段 | 土豆角 | 菠萝 | 西兰花 |
|---|---|---|---|
| 初筛与带压静态精算 | `broad_a` 的 52 个全测 | `broad_a` 抽取 180 个 | `broad_a` 抽取 180 个 |
| 相同邻域精算 195 次 | 157 个通过，0 个双正 | 148 个通过，148 个双正 | 152 个通过，9 个双正 |
| 夹位排序与终点 | `moving_a → e_m` | `moving_a → seats → e_m` | `moving_a → seats → e_short` |
| 转腕候选 | `smooth_m → swing_m → polish_m` | `stable_m` | `short_m` |
| 落盘与重测 | `motion_smooth → comparison → delivery` | `motion_smooth → comparison → delivery` | `motion_smooth → comparison → delivery` |

三张图均以 262,144 点原生几何范围内的 Sobol 提案起步，种子为 8451。对几何合法数超过 180 的场景，优先取前 126 个力学粗排提案，再按同一种子从其余提案抽取 54 个。实跑对应 [广域搜索](../scripts/pinch_floor.py) 和 [定额搜索](../scripts/pinch_floor_grow.py)。邻域一律由 [pinch_floor_search.py](../scripts/pinch_floor_search.py) 的 `moving` 分支提出，设置为 `--scale .82 --level 13 --quota 195 --seed 454`。

原夹位双侧均有投影余量时，[夹位排序](../scripts/pinch_floor_seats.py)在静态力学容量上增加与弱侧余量相关的奖励，鼓励投影夹持线穿过物体中心。弱侧余量为零时这项奖励为零，按容量排序。取前三个夹位，用相同的 65,536 个原生终点提案、物体离盘高度、右侧出口、避障和相机要求。保留 [原生终点排序](../scripts/pinch_floor_endpoints.py)，西兰花的合法终点较多，采用 [限额枚举](../scripts/pinch_floor_stream.py) 每组前 384 个合格终点。另一项西兰花全枚举在选定动作后主动停止，保留 [停止记录](../outputs/pickup_transfer_20261213/pinch_floor1/e_m/broccoli_chopsticks/stopped.json)，未从该项交付控制。

- 当闭合时已存在双侧正余量，使用 [pinch_floor_stable.py](../scripts/pinch_floor_stable.py) 优先保留视线方向与接触法向内积的符号，比较最差帧、最差 9 帧均值和偏心量。菠萝的终点复核数为每组 24，西兰花为每组 18。
- 当闭合时没有双侧正余量，依次运行 [pinch_floor_ray.py](../scripts/pinch_floor_ray.py) 的 `--smooth --count 36`、[pinch_floor_swing.py](../scripts/pinch_floor_swing.py) 的 `--count 9`、[pinch_floor_polish.py](../scripts/pinch_floor_polish.py) 的 `--count 5 --level 6`，优化较早取得双侧正余量的时刻与中段余量。两条搜索分支使用同一刚体曲线和相同硬约束。
- [pinch_floor_bind.py](../scripts/pinch_floor_bind.py) 参数为场景名、输出标签、转腕候选标签和 `--smooth --limit 22 --emit`。土豆角使用 `--quota 9 --reference approach`，另两者使用 `--quota 7 --reference force`。这两种引用仅用于核对历史控制。
- 参考项由 [pinch_floor_metrics.py](../scripts/pinch_floor_metrics.py) 写入 `references`。土豆角引用 `motion_b motion_c --reference approach`，另两者引用 `force_motion_b --reference force`。以 [pinch_floor_report.py](../scripts/pinch_floor_report.py) 的 `comparison motion_smooth` 和对应引用组重测，再由 [pinch_floor_collect.py](../scripts/pinch_floor_collect.py) 的 `delivery comparison` 汇总。每种控制均在自身场景内对比，受力、投影、标签和运动指标各用同一计算函数。


