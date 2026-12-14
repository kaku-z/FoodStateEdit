# 两张单点开发场景的筷夹迁移

## 对照与范围

2026-12-13，本地 CPU 单进程单线程。只用 `dev_extra/inputs/s07` 炖牛肉与 `dev_extra/inputs/s08` 炸鸡各自的单点场景、表面和身份摘要。两个原始网格结果仍计作拒绝，本次单列迁移尝试。沿用 [原受力搜索](FORCE_GRIP_20261213.md) 的物体全尺寸、姿态范围、相机、邻物、开合压缩与撤离判定。未裁小物体、旋转原照片、调整夹持尺寸或按场景选取阈值。未训练、未调用生成模型、未访问独立评价数据。

取 $W$ 为估计盘宽，法向力总额为 $5mg$，摩擦系数 0.4，接触带半宽 $0.0005W$，每个接触点 12 条锥射线，压缩 8% 保体积。开口上限 $0.252W$，至少留 $0.027W$ 行程。双筷接触轴向上界为 $0.004W$，接触法向与对夹方向点积至少 0.70，邻物间隙至少 $0.001W$。保留右侧进入、可见接触和实际运动检查。

## s07 炖牛肉

[原网格](../outputs/pickup_transfer_20261213/dev_extra/grid/s07_chopsticks.log) 中有 23,321 个粗接触姿态，最佳邻物间隙 $0.00075087W$，仍不足 $0.001W$。本次复算重现这一值。对固定姿态，取部分邻物的最小间隙是所有邻物最小间隙的上界。只有上界可能获胜或达标的姿态才需遍历全部 14,706 个邻物柱。这样可求给定有限样本的最大间隙。

[初轮 236,912 个提案](../outputs/pickup_transfer_20261213/force_extra/audit_a/s07_chopsticks/audit.json) 中 65,133 个满足初始截面限制，53,804 个保留离盘高度和握持方向，50,560 个通过初步右边缘检查，只有 1 个粗姿态过邻物关。该姿态加密前后如下。

| 检查量 | 2 级表面 | 9 级表面 |
|---|---:|---:|
| 表面样本数 | 6,686 | 23,542 |
| 夹持宽度 / $W$ | 0.116882 | 0.128170 |
| 最大轴向偏出 / $W$ | 0.002473 | 0.006204 |
| 最弱法向一致度 | 0.1547 | 0.2661 |
| 最小邻物间隙 / $W$ | +0.002043 | −0.003115 |

粗筛只记录法向一致度，密筛才执行其下限。加密之后，触点越过允许筷尖截面，两侧法向无法形成合格对夹，且一根筷子穿入邻物柱。该姿态夹持宽度仍小于允许的 $0.225W$，不能简单看作物体过宽。初轮因精筛池为空，触发了原优化器的[空候选断言](../outputs/pickup_transfer_20261213/force_extra/records/search_a/s07_chopsticks/failure.json)。

原优化器的局部搜索要以精筛中保留的候选为中心。空池时独立调用同版本的两个全局提案器，保留采样和筛选设置，不注入起始抓取。约束边界采样 [1,048,576 个](../outputs/pickup_transfer_20261213/force_extra/records/faces_a/s07_chopsticks/run.log) 中仅 5 个在粗筛后保留，精筛为 0。图像右边缘采样 [262,144 个](../outputs/pickup_transfer_20261213/force_extra/records/edge_a/s07_chopsticks/run.log) 中粗筛保留 0。两轮的拒绝原因分别保存在 [faces_a](../outputs/pickup_transfer_20261213/force_extra/faces_a/s07_chopsticks/result.json) 和 [edge_a](../outputs/pickup_transfer_20261213/force_extra/edge_a/s07_chopsticks/result.json)。这里没有可用的受压对夹，法向力与容限都未测量。

## s08 炸鸡

[原网格](../outputs/pickup_transfer_20261213/dev_extra/grid/s08_chopsticks.log) 从 1,777 个粗接触中留下 595 个。22 个精化抓点中 7 个触发固定侧干涉，1 个在初触时碰邻物，8 个在闭合过程中碰邻物，余 6 个未通过平衡求解。

将静态负载写成 $b=(f,0)$，$f$ 为工具坐标中的单位支撑力，力矩相对受压后的质量中心 $C$。令 $G$ 的每一列为单位法向力的一条摩擦锥射线及其对 $C$ 的力矩。原求解器求

$$
\beta=\max_{\lambda\ge 0}\{\beta\ge0\mid G\lambda=\beta b,\ \mathbf{1}^\top\lambda\le1\}.
$$

在此模型下 $\beta>0$ 时需法向力总和至少 $mg/\beta$，精确零值表示不能支撑非零标称负载。$5mg$ 预算要求 $\beta\ge0.2$。统计的“留档”是实际带 $\beta$ 的候选条目，包含局部优化轮和此前档案，不是所有采样数。被几何剔除或被分离超平面的上界提前排除者没有混入分母。

| 阶段 | 初次提案数 | 初次精筛可用 | 累计留档 | 留档最大 $\beta$ | 静态通过 |
|---|---:|---:|---:|---:|---:|
| [初轮](../outputs/pickup_transfer_20261213/force_extra/records/search_a/s08_chopsticks/run.log) | 236,912 | 49 | 937 | 0.024625 | 0 |
| [约束边界](../outputs/pickup_transfer_20261213/force_extra/records/expand_a/s08_chopsticks/run.log) | 1,048,576 | 315 | 1,445 | 0.028779 | 0 |
| [右边缘](../outputs/pickup_transfer_20261213/force_extra/records/boundary_a/s08_chopsticks/run.log) | 262,144 | 122 | 1,715 | 0.028779 | 0 |
| [质心附近](../outputs/pickup_transfer_20261213/force_extra/records/corridor_a/s08_chopsticks/run.log) | 131,072 | 17 | 1,729 | 0.028779 | 0 |

### 力矩与邻物分别限制什么

[静态最大值 e4_310](../outputs/pickup_transfer_20261213/force_extra/witness_a/s08_chopsticks/witness.json) 的两侧接触带含 16 和 24 个采样点。若仅匹配支撑力，需要 $2.3831mg$。同时平衡三个力矩分量需 $34.7472mg$。其对偶解 $y$ 满足 $y^\top b=1$ 且 $\max(0,\max_j y^\top G_j)=0.0287793$，所以 $5mg$ 预算在该方向至多达到目标的 14.39%。

再取两侧接触点均值 $x_1,x_2$ 构成的轴向单位向量 $a$。以 $u=(a\times(C-x_1),a)$ 投影任意六维力和力矩，即得到绕这条轴的力矩。仅保留这一分量，$5mg$ 的可达区间为

$$
5\left[\min(0,\min_j u^\top G_j),\ \max(0,\max_j u^\top G_j)\right]
=[-0.011761,\ 0.015466].
$$

需求 $u^\top b=0.022904$，超过上界 $0.007437$，单位均为 $mgW$。即使放开其余五个平衡条件，单独消除这一轴的翻转趋势也至少要 $7.4044mg$。

此外该姿态在初触、完成受压两端的最小间隙均有 $0.003929W$，从张开到压紧的完整扫掠间隙下界却为 $-0.009298W$。原生动作测试 [前 32 个分散候选](../outputs/pickup_transfer_20261213/force_extra/motion_a/s08_chopsticks/flight_summary.json) 全部触发 `neighbour_during_press`。因此静态最大值本身不能作为可执行方案。

### 先检查闭合，再测撤离

为排除这 32 个候选恰好集中在狭窄部位的影响，将原有闭合扫掠检查移到短名单之前，逐一重建并检查 1,729 条留档姿态。没有更改扫掠步长、开口、姿态或间隙限制。[通过闭合的 297 条](../outputs/pickup_transfer_20261213/force_extra/closure_a/s08_chopsticks/search.json) 中有 53 条的 $\beta$ 为正。静态容量最佳的 `4_210` 宽 $0.152316W$，闭合间隙 $0.028897W$，只平衡支撑力需 $3.0871mg$，只绕接触轴平衡需至少 $7.0131mg$，完整静态平衡需 $51.7176mg$。绕轴需求 $-0.023610mgW$ 已低于预算能给出的下限 $-0.016833mgW$。

[原撤离程序](../outputs/pickup_transfer_20261213/force_extra/motion_b/s08_chopsticks/flight_summary.json) 生成并检查了 6 条 f30 至 f64 的撤离段，每一条的 35 帧均超预算。按全程最小 $\beta$ 排名，`4_210` 仍最好。其空中最小邻物间隙 $0.029393W$，接触可见比例最低 0.6077，筷身右边缘最小裕量 8.88 像素。[用存档轨迹复算](../outputs/pickup_transfer_20261213/force_extra/explained_b/s08_chopsticks/explanation.json)，f35 所需总法向力最大，为 $53.7310mg$。同帧只约束三维合力需 $3.2222mg$。在该姿态上，力矩平衡已经足以判定失败。既然标称负载不可行，容限为未定义的 `null`，不能写成半径为零的可行盒。拒绝发生在绑定进入段前，未核验这条候选的完整进场。

保持接触与惯量不变，只将每一帧的负载力矩改为 $\tau_t+\delta\times f_t$，对所有帧共用同一个工具坐标偏移量，最小 $\|\delta\|_\infty$ 为 $0.039227W$。这是固定接触下的假想作用线修正量。它不代表可以把夹持点直接平移这段距离，也没有用来改动质量中心或输出控制。

用同一套[反向提案器](../outputs/pickup_transfer_20261213/force_extra/records/inverse_a/s08_chopsticks/run.log) 将上式结果转成新的抓取初值，再以真实表面重做闭合。262,144 次提案中 50 个进入精化，34 个由对偶上界剪枝，1 个在扫掠时与邻物冲突，剩余 15 个的 $\beta$ 在求解精度内均为 0。没有产生可替代方案。

## 结论与范围

两张均拒绝。s07 停在几何阶段，s08 在避开邻物后仍受抗翻转力矩限制。原图、分割、相机和物体均未改动。此次迁移没有写入任何控制文件或完成标记。s08 的 [rejected_transfer.npz](../outputs/pickup_transfer_20261213/force_extra/motion_b/s08_chopsticks/rejected_transfer.npz) 只有受力失败的 35 帧撤离段，供诊断使用。

该负结果属于本次有限搜索和当前接触模型。加密后过不了几何关并不证明连续姿态空间没有解。最小法向力、偏移与否决证据都针对给定几何、假定的均匀密度、尺度及摩擦锥。照片估计的遮挡区域、邻物柱和表面法向可能有误。没有得到实物夹取能力或视觉自然性的测量。

## 重现

在 paper_release 根目录，用以下 PowerShell 命令逐条执行。所有标签指向新目录。每次启动写入 `force_extra/records/<标签>/<场景>_chopsticks/`，保存输入、原日志和脚本哈希。普通拒绝在对应结果 JSON 中，运行异常单独留存 `failure.json`。SciPy 会提示线程选项直接传给 HiGHS，仍设 1 线程。s07 初轮有意保留求解器的空池断言，只有这一原因允许进入后续的空池诊断。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
py -3.13 -B scripts/force_extra.py s07 search search_new
py -3.13 -B scripts/force_extra_empty.py s07 audit audit_new --previous search_new
py -3.13 -B scripts/force_extra_empty.py s07 faces faces_new --previous search_new
py -3.13 -B scripts/force_extra_empty.py s07 edge edge_new --previous search_new

py -3.13 -B scripts/force_extra.py s08 search search_new
py -3.13 -B scripts/force_extra.py s08 expand expand_new --previous search_new
py -3.13 -B scripts/force_extra.py s08 boundary boundary_new --previous expand_new
py -3.13 -B scripts/force_extra_witness.py s08 witness_new --previous boundary_new
py -3.13 -B scripts/force_extra.py s08 motion motion_new --previous boundary_new
py -3.13 -B scripts/force_extra.py s08 corridor corridor_new --previous boundary_new
py -3.13 -B scripts/force_extra_closure.py s08 closure_new --previous corridor_new
py -3.13 -B scripts/force_extra.py s08 motion clear_motion_new --previous closure_new
py -3.13 -B scripts/force_extra.py s08 explain explained_new --previous clear_motion_new
py -3.13 -B scripts/force_extra_inverse.py s08 inverse_new --previous clear_motion_new --explanation explained_new
~~~

