# 以法向力预算选择筷子夹持几何

2026-12-13，三张 cross 开发场景，CPU 单进程单线程。三图共用同一个求解器。输入仅为当前场景的 scene.npz、surface.npz 及其 identity.json。旧 grid1 只用于事后比较。未读独立测试集，未调用视频生成模型。

## 可复用结果

总法向力上限取食物重量的 5 倍，摩擦系数取 0.4，接触带取 $0.0005W$。$W$ 表示盘宽。所有通过判断均以新相机轨迹的 f30 至 f64 共 35 帧为准。

| 场景 | 原峰值 / $mg$ | 新峰值 / $mg$ | 原容限 / $W$ | 新容限 / $W$ | 最差帧 | 结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| broccoli | 4.0516 | 2.7021 | 0.00114346 | 0.01075456 | 34 | 通过 |
| pineapple | 7.2882 | 3.6937 | 超预算 | 0.00085216 | 61 | 通过 |
| potato | 220.0972 | 11.9184 | 超预算 | 超预算 | 34 | 35 帧全部拒绝 |

峰值指逐帧最小总法向力的最大值。容限是工具坐标下等效作用点偏移盒的半边长。broccoli 的半边长增至原来的 9.41 倍。若假设盘宽为 0.25 m，broccoli 和 pineapple 对应每个坐标分量约 2.69 mm 和 0.213 mm。后者对接触或重心误差仍很敏感。

项目根目录下的结果目录是 **outputs/pickup_transfer_20261213/force_grip/**。后续合成请只使用以下两组。

- [motion_b/broccoli_chopsticks](../outputs/pickup_transfer_20261213/force_grip/motion_b/broccoli_chopsticks/)
- [motion_b/pineapple_chopsticks](../outputs/pickup_transfer_20261213/force_grip/motion_b/pineapple_chopsticks/)

两组均由原生 run_pickup_scene.emit 产生 65 帧 control.npz、motion.npz 和 complete.json，保留 request.json、withdraw.json、engage.json、pressure.json 与 bound_contact.json。新增 com_margin.json 记录逐帧容量、容限和限制平面。已从磁盘重读动作及控制帧，复算的最差载荷与容限和规划时一致。可查 [发布清单及哈希](../outputs/pickup_transfer_20261213/force_grip/release/manifest.json)。

[motion_b/potato_chopsticks](../outputs/pickup_transfer_20261213/force_grip/motion_b/potato_chopsticks/) 只保留了被拒绝的候选、f30 至 f64 的 rejected_transfer.npz 及判据。没有生成可供下游使用的 control.npz、motion.npz 或 complete.json。没有给这条候选补做接近阶段或把它当成完整可执行动作。

## 夹持几何与力矩条件

搜索变量是偏航角、俯仰角、绕筷轴滚转角、水平轴向偏置 $a$ 和闭合参考高度 $z$。沿用原始角度范围 $[-52,56]^\circ$、$[25,61]^\circ$、$[-12,12]^\circ$，$a\in[-0.055,0.055]W$，$z\in[0.011,0.045]W$。握点、锥度、开口上限 $0.252W$、最少预留行程 $0.027W$ 和等体积压缩 8% 均保持原值。时间基准为 24 Hz，原生轨迹函数的时间参数是帧号的一半。

| 场景 | 偏航角 | 俯仰角 | 滚转角 | $a/W$ | $z/W$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| broccoli | 4.3101° | 52.5185° | 10.9726° | 0.006806 | 0.025846 |
| pineapple | −21.0517° | 60.7207° | −9.0809° | −0.000362 | 0.018889 |
| potato 拒绝候选 | 9.1435° | 61.0000° | 11.6113° | −0.017106 | 0.014147 |

设两片压缩接触区中心为 $x_1,x_2$，$e=(x_2-x_1)/\|x_2-x_1\|$，$C$ 为压缩后均质实体中心。此后坐标均以盘宽归一化。载荷 $b=(f,\tau)$ 及接触矩阵 $G$ 沿用 [support_wrench.py](../foodstateedit/utensils/support_wrench.py) 的坐标与单位。对穿过两片接触区的轴取矩，得到

$$
v=(e\times(C-x_1),e),\qquad v^\top b=e^\top((C-x_1)\times f+\tau).
$$

理想点接触在这条轴上不能提供力矩。因此粗筛优先让重力线靠近该轴，再计入法向一致性和向上分量。面接触时令 $u_j=v^\top G_j$，预算为 $H$，任一可行载荷的轴向力矩应落在 $[L,U]=H[\min(0,\min_j u_j),\max(0,\max_j u_j)]$。对于偏移盒 $\|\delta\|_\infty\le r$，额外力矩的投影至多为 $r\|f\times e\|_1$，所以

$$
r\le\frac{\min(U-v^\top b,\ v^\top b-L)}{\|f\times e\|_1}.
$$

这是预算约束下的必要上界。代码在静态精算时核对该界。最终通过需要完整六维平衡，具体八角线性规划见 [COM_MARGIN_20261213.md](COM_MARGIN_20261213.md)。

## 搜索与淘汰

1. 对原网格和低差异连续样本共 236,912 组姿态求双侧闭合。保持接触截面、离盘高度、右边缘出口、邻物下延柱、法向一致度至少 0.70 等限制。按 2、9、13 级表面加密依次筛选，并用原始 refine_jaws 精查网格、接触和投影。
2. 用 contact_law 解固定筷接触与活动筷转角，基于实际压缩几何建立每点 12 条射线的摩擦锥。以 $\beta=\max\{t\mid G\lambda=tb,\lambda\ge0,\mathbf1^\top\lambda\le1\}$ 表示容量。$\beta<0.2$ 时已超预算。搜索阶段额外引入带罚残差，让锥外候选也能排序。该残差只影响下一批采样位置，所有报告的容量、最小法向力及容限均用原始 $G$ 求解。
3. 静态可行候选先按作用点容限、容量、可见接触和遮挡排序，多起点扰动后重算。初轮加四轮局部搜索，broccoli 的 560 个精算候选中有 276 个通过静态及压合筛选，pineapple 为 265/560，potato 为 0/912。每图另以原生 joint_camera.withdraw 求 6 条实际撤离路线，按 35 帧最小容限选取，名义均不可行时按最低容量选出拒绝样本。
4. 静态没有可行候选时，再采样角度边界和交点、反求近盘高度与右边缘射线，继续搜索。对任意已有平面 $y$ 和新几何，只要 $y^\top b'>0$ 就有

$$
\beta(G',b')\le\frac{\max(0,\max_j y^\top G'_j)}{y^\top b'}.
$$

每次都用新接触矩阵 $G'$ 重算分子。这个上界允许淘汰不可能超越当前门槛的候选。potato 的角度边界扫描覆盖 1,048,576 点，加上局部扰动后得到 1,470 个精算或平面淘汰记录。接近盘面及视野边界的反解又产生 967 条。补充搜索从邻物限制的两侧逼近中心夹持区域，得到 606 个不同的合法提案，其中 600 个被容量上界淘汰，余下 6 个仍超预算。有限搜索不构成对所有连续姿态的不可行证明。

## 实施时的失败和修正

初次 motion_a 中，broccoli 的第一帧有一个张开的筷尖越过右边缘，但仍在画面下方。其最左投影约为 632.34 px，对应纵坐标 485.79 px。原生渲染器报告 unexpected missing utensil。保留该次日志和部分输出，未更改渲染器或可见性断言。

为使开口通过画面，新增一个沿盘面纵轴 $d$ 的最小平移 $\alpha W d$。在接近时钟重映射前用 $w(t)=1-\operatorname{smooth}(t/6)$ 平滑归零，$t\ge6$ 时不再移动。每个圆头顶点的投影满足

$$
p'=KX+\alpha w(t)WKd,\qquad 22p'_z\le p'_y\le458p'_z.
$$

在原始 12 Hz 时间单位内以 $1/48$ 为间隔求这些线性不等式的交集，限制 $|\alpha|\le0.13$，选离零最近的解，再重新求避障抬升和全程间隙。无可行区间时拒绝候选。broccoli 的 $\alpha=-0.081197$，pineapple 的 $\alpha=0$。两者最初的最左投影均大于 660 px。相机标定、筷轴姿态、压合与携带阶段保持不变。

通过的两条路线均执行原生 squeeze、grasp、check_path、along_path 和 emit。压合间隙的最大绝对值分别为 $3.71\times10^{-5}W$、$2.08\times10^{-5}W$。1,025 个全程邻物检查点的最小间隙分别为 $0.001979W$、$0.005136W$，最小离盘间隙分别为 $0.002373W$、$0.005170W$。携带时右边缘两个筷轴交点最小间隔分别为 93.55 px、49.87 px。

## potato 的失效原因

峰值从 220.10 降至 11.92 倍重量，仍超过 5 倍预算。在最差的 f34，单独满足三维合力只需 3.184 倍重量，加上力矩才升至 11.918 倍。实际限制来自作用线与可提供力矩的接触区之间的偏差。

进一步只作诊断。假设所有帧可以共享一个等效作用点偏移 $\delta$，而合力、惯量和接触几何不变。每个失败帧给出 $G^\top y\le q\mathbf1$ 的分离平面，从而得到必要条件

$$
(f_t\times y_\tau)^\top\delta\le Hq-y^\top b_t.
$$

累积平面后，最小化满足这些条件的 $\|\delta\|_\infty$，再对全部 35 帧重新检查。下界依次为 0、0.00740519、0.00877588，最后一步最小容量为 0.2，达到边界。即使只改变作用线，最小共同修正仍需约 $0.008776W$，在 25 cm 盘宽下约为 2.19 mm。该偏移未写入任何几何或动作。

最后把这条线反投影成新的抓取候选。对每个朝向，反解工具坐标中可自由平移的两个分量，第三个分量仍由双筷真实闭合决定。262,144 个提案中 173 个通过邻物粗筛，只有 2 个通过密集几何检查。它们的实际容量及容量上界分别为 0.06501 和 0.07240，仍低于 0.2。详见 [拒绝记录](../outputs/pickup_transfer_20261213/force_grip/motion_b/potato_chopsticks/result.json) 和 [等效作用线诊断](../outputs/pickup_transfer_20261213/force_grip/explained_b/potato_chopsticks/explanation.json)。

## 复现

从仓库根目录运行。每个版本名在同一场景下只能使用一次。第一步和第二步之间按静态结果决定是否扩展，三个输入适用同一规则。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$T = 'outputs/pickup_transfer_20261213/force_grip'
foreach ($scene in 'broccoli','pineapple','potato') {
    $src = "outputs/pickup_transfer_20261213/cross/inputs/$scene"
    $key = $scene + '_chopsticks'
    py -3.13 -B scripts/force_grip.py $src search_new
    if ($LASTEXITCODE -ne 0) { throw 'search failed' }
    $proposals = 'search_new'
    $metadata = Get-Content -Raw "$T/$proposals/$key/search.json" | ConvertFrom-Json
    if ($metadata.static_pass -eq 0) {
        py -3.13 -B scripts/force_expand.py $src expand_new --initial $proposals
        if ($LASTEXITCODE -ne 0) { throw 'expansion failed' }
        $proposals = 'expand_new'
        $metadata = Get-Content -Raw "$T/$proposals/$key/search.json" | ConvertFrom-Json
        if ($metadata.static_pass -eq 0) {
            py -3.13 -B scripts/force_boundary.py $src boundary_new --initial $proposals
            if ($LASTEXITCODE -ne 0) { throw 'boundary solve failed' }
            $proposals = 'boundary_new'
        }
    }
    py -3.13 -B scripts/force_grip.py $src motion_new --proposals $proposals
    if ($LASTEXITCODE -ne 0) { throw 'motion failed' }
    py -3.13 -B scripts/force_explain.py $src motion_new explained_new
    if ($LASTEXITCODE -ne 0) { throw 'certificate failed' }
}
~~~

原始记录中搜索阶段分别叫 search_a、expand_a、boundary_a，最终动作叫 motion_b，复算叫 explained_b。对于静态一直失败且存在等效修正的样本，额外的两轮搜索命令为以下两行，$src 指向对应样本。其结果在 corridor_a 和 inverse_a 中保留，均未取代原候选。

~~~powershell
py -3.13 -B scripts/force_corridor.py $src corridor_new --initial boundary_new
py -3.13 -B scripts/force_inverse.py $src inverse_new --source motion_new --explanation explained_new
~~~

本次仅针对开发场景的模型化接触可行性。总法向力门槛、摩擦、均匀密度与尺度均为假设。候选允许按帧重新分配接触力，没有实物摩擦标定、压强或损伤约束，也没有测人类观看时的运动自然性。
