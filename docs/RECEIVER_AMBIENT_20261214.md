# 叉取后露出区域的遮挡、色调与纹理

**红盘上的硬边明显减弱，鸡肉下方仍可辨认原选区。** 六张开发图共用同一组公式。香肠移开后，露出位置从左下暗部连续过渡到右上的亮盘面。鸡肉的底色随周围酱汁变化，局部出现亮斑，左侧与下方仍有台阶状边缘。酱汁的纹理也可能被误看成食物残留。烤土豆右侧的小亮痕还在。这里检验的是交给生成模型的控制序列，不能推断模型成片的改善程度。

## 先看控制图

每组三列依次为输入照片、先前 `bed_shift1` 控制和本次 `ambient_control1` 控制。三列共用原生像素坐标。下图汇总时各行缩放到相同显示宽度。[第 36 帧](../outputs/pickup_transfer_20261213/ambient_report1/f36.png)与[第 44 帧](../outputs/pickup_transfer_20261213/ambient_report1/f44.png)可检查抬起过程。放大检查请看后表中的各图链接。

![六个叉取动作的源位置与第 64 帧](../outputs/pickup_transfer_20261213/ambient_report1/f64.png)

表内差值均为原选区内相对 `bed_shift1` 的 8 位 RGB 平均绝对差。时间对照每行按原生分辨率显示第 30、34、36、40、44、52、64 帧。

| 开发图 | 时间对照 | 末帧变化像素 | 末帧差值 | 第 31 至 64 帧区内平均差值 |
| --- | --- | ---: | ---: | ---: |
| [香肠](../outputs/pickup_transfer_20261213/ambient_control1/sausage_fork/f64.png) | [七帧](../outputs/pickup_transfer_20261213/ambient_report1/sausage_fork_motion.png) | 2893 | 20.242 | 14.868 |
| [鸡肉](../outputs/pickup_transfer_20261213/ambient_control1/chicken_fork/f64.png) | [七帧](../outputs/pickup_transfer_20261213/ambient_report1/chicken_fork_motion.png) | 19857 | 10.839 | 7.362 |
| [烤土豆](../outputs/pickup_transfer_20261213/ambient_control1/roast_fork/f64.png) | [七帧](../outputs/pickup_transfer_20261213/ambient_report1/roast_fork_motion.png) | 3077 | 0.295 | 0.228 |
| [土豆角](../outputs/pickup_transfer_20261213/ambient_control1/potato_fork/f64.png) | [七帧](../outputs/pickup_transfer_20261213/ambient_report1/potato_fork_motion.png) | 50 | 0.011 | 0.007 |
| [西兰花](../outputs/pickup_transfer_20261213/ambient_control1/broccoli_fork/f64.png) | [七帧](../outputs/pickup_transfer_20261213/ambient_report1/broccoli_fork_motion.png) | 0 | 0.000 | 0.000 |
| [菠萝](../outputs/pickup_transfer_20261213/ambient_control1/pineapple_fork/f64.png) | [七帧](../outputs/pickup_transfer_20261213/ambient_report1/pineapple_fork_motion.png) | 0 | 0.000 | 0.000 |

[六组控制与两版基线逐帧核对](../outputs/pickup_transfer_20261213/ambient_report1/summary.json)覆盖 390 帧。每组 `control.npz` 含 `uint8 xor[65,480,640,3]` 和 `uint8 labels[65,480,640]`。沿时间轴累计逐位异或即可还原原生 RGB。以下结果覆盖六组控制。

- 输入照片与第 0 帧相同。相对 `ray1` 和 `bed_shift1`，第 0 至 30 帧 RGB 相同，65 帧标签相同。
- 第 31 至 64 帧共 204 帧按原轨迹重新渲染。只能在原选区内且当前标签为 0 的像素发生变化。选区外、叉子和移动食物上的变化均为 0 像素。
- 沿用 `ray1` 的运动、配对关系、光照、动态投影、相机、食物网格、贴图与叉子着色。只在调用 `frame` 之前替换当前可见的静态接收面。器具反射里的环境仍用原底图。本次控制均在本机 CPU 上生成。没有修改照片、已有控制或模型视频。

### 静态底图的定量对照

以下统计在移除原有投影、尚未叠加移动物体阴影的统一光照下计算。数值与上表经过曝光和遮挡合成的 8 位控制图不同。边界统计枚举跨越选区的全部水平与竖直相邻像素，取三个通道绝对跳变的均值。真实食物边缘也可能有色差，数值小不能单独证明视觉自然。

| 开发图 | 先前底图跨界 RGB | 单独照明预测 | 完整底图 | 与先前底图的区内平均 RGB 绝对差 | 新估计的权重 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [香肠](../outputs/pickup_transfer_20261213/ambient11/sausage_fork.png) | 7.32 | 11.71 | 1.56 | 20.242 | 0.96230 |
| [鸡肉](../outputs/pickup_transfer_20261213/ambient11/chicken_fork.png) | 4.70 | 19.10 | 3.67 | 10.849 | 0.98107 |
| [烤土豆](../outputs/pickup_transfer_20261213/ambient11/roast_fork.png) | 20.70 | 70.17 | 20.61 | 0.304 | 0.00665 |
| [土豆角](../outputs/pickup_transfer_20261213/ambient11/potato_fork.png) | 5.86 | 17.96 | 5.86 | 0.010 | 0.00079 |
| [西兰花](../outputs/pickup_transfer_20261213/ambient11/broccoli_fork.png) | 0.28 | 13.81 | 0.28 | 0 | 0 |
| [菠萝](../outputs/pickup_transfer_20261213/ambient11/pineapple_fork.png) | 6.84 | 26.64 | 6.84 | 0 | 0 |

[静态预测记录](../outputs/pickup_transfer_20261213/ambient11/summary.json)保留各阶段的原始值。西兰花和菠萝的有效接触观测权重仅约 1.63 和 0.000002，按下文的连续权重公式落在零权重区间。两组仍完整计算新估计并重新渲染，输出相对 `bed_shift1` 完全相同。与更早的 `ray1` 相比，六组均有非零变化。

[红盘](../outputs/pickup_transfer_20261213/ambient11/sausage_fork_evidence.png)和[鸡肉](../outputs/pickup_transfer_20261213/ambient11/chicken_fork_evidence.png)的中间结果展示了邻物高度、可见度与照明预测，可逐步检查底色的来源。

## 接收面的计算

[核心求解器](../scripts/receiver_ambient.py)接收当前相机、深度状态和可见盘面标注。它不接收照片名、食物类别、视频、控制帧或额外选区。以下常数均为在这六张开发照片上探索的启发式参数。看不见的真实盘面缺少真值。

### 1. 从邻物高度估算半球可见度

沿用 [bed 的观测与移开后照明基准](BED_20261213.md)。令 $M$ 为原选区、$R=\sqrt{|M|/\pi}$、$A$ 为原生 `cam['region']`。颜色样本来自选区外，用原有阴影系数 $g$ 和旧遮挡率 $V_0$ 换算 $P\exp(gV_0)$。真实合成边界条件在 $A$ 内使用旧 `clean`，在 $A$ 外使用 $P\exp(gV_0)$。

按内参和深度回投原场景，用盘面法向量计算相对高度 $h$，以盘宽 $W$ 为单位。选区中位高度 $h_0$ 提供尺度。选区置零，外侧扣除 $0.18h_0$ 的低起伏，经平滑门控、上限 $2h_0$、半径约 $0.10R$ 的形态学开运算及相机点扩散模糊后再将选区清零，得 $H$。遮挡高度只依赖几何，不依赖 RGB。

在盘面切向平面中均匀取 40 个方位。每个方位采 26 个对数间距半径，范围相当于目标中心的 1.5 至 $3R$ 个像素。将各采样位置通过原相机投影，双线性读取高度。对每条射线取最大向上斜率，再积分可见方向的余弦加权辐照度。

$$
s_\theta(p)=\max_r\left(0,\frac{H(\pi(X_p+r e_\theta))-H(p)}{r}\right),
\qquad v_\theta(p)=\frac{1}{1+s_\theta(p)^2}.
$$

$X_p$ 是像素射线与拟合盘面的交点，$r$ 和 $H$ 使用同一长度单位。出画即停止采样。该模型只刻画可见高度场，无法重建邻物悬空部分、画外遮挡或隐藏的盘面曲率。将 $v_\theta$ 的均值及一阶余弦、正弦矩记为 $(V_0',V_c,V_s)$，对有限角度采样做归一化高斯平滑。

### 2. 从可见材料校准曝光

以低高度邻域的稳健色调 $C$ 表示材料。将每个可见样本 $I$ 投影到色彩方向 $\alpha=I^\top C/(C^\top C)$。偏离该方向的像素按下式降低置信度。

$$
p=\exp\left(-\frac{\|I-\alpha C\|^2}{2(7+0.045\alpha\|C\|)^2}\right).
$$

取 $v=0.04+0.96V_0'$，对距离选区不足 $R$ 的外侧样本，用 $[1,\log v,0.96V_c/v,0.96V_s/v]$ 拟合 $\log[(\alpha+\epsilon)/(1+\epsilon)]$，其中 $\epsilon=8/\|C\|$。样本权重随 $p$、距选区的距离和偏离盘面的高度变化。使用六轮稳健加权最小二乘，曝光系数以 $1/2.2$ 为先验，限制其非负并约束一阶方向系数的模长。用外侧实测的对数通道响应将标量曝光转回 RGB，再以掩膜归一化卷积估计邻域缓慢变化的反射残差。

### 3. 分两个尺度接合

只用未被 `cam['region']` 修复且距选区超过两倍点扩散尺度的邻域，估计宽接触带的对数色。材料、距离和相对高度共同决定权重。接触带观测质量低时，以旧接收面作带权先验。先对选区内解带屏蔽项的四邻域拉普拉斯方程，内部受上一步预测约束，长度为 $0.30R$。再以两倍点扩散尺度求一次短程残差，匹配实际合成边界。仅在连续外侧样本处加入截断斜率。两个稀疏系统均断言最大绝对残差小于 $10^{-9}$。

对可信材料的高通残差做同尺度余弦窗口重叠取样，窗口平方和为 1，匹配可见区域的高频亮度能量。若 $0.075R$ 与 $0.28R$ 两级高斯之差的方差低于可见材料，再按实测颜色协方差方向补入受限的平滑随机场，去掉仿射趋势。固定种子为 1138 和 9341，每张图只合成一次。六组里只有鸡肉的中尺度方差不足。亮斑和酱汁花纹属于统计估计，实物位置与形状无法验证。

### 4. 让真实接触观测决定影响程度

在 $0<d(M)\le 0.25R$ 的外圈用移开后基准色计算 $p$。拟合四个曝光系数，保守扣除四个单位观测的权重。经验可靠度与最终混合权重为

$$
q=\frac{\max(0,\sum_{i\notin A}p_i^2-4)}{\sum_i p_i^2},
\qquad k=\frac{q^2}{q^2+(1/8)^2}.
$$

在 $\log(\mathrm{RGB}+8)$ 空间，以 $k$ 混入新估计，保留 $1-k$ 的上一版 `bed_receiver` 底图。门控依赖旧渲染器的修复范围，无法将权重解释成经过标定的成功概率。`float32` 写回后核验选区外精确相等，并记录相对两版基线的绝对差。

## 哪些改进来自遮挡

![红盘局部的可见度、单独照明预测和对照](../outputs/pickup_transfer_20261213/ambient_audit3/sausage_fork.png)

[鸡肉的相同检验](../outputs/pickup_transfer_20261213/ambient_audit3/chicken_fork.png)与[六组完整记录](../outputs/pickup_transfer_20261213/ambient_audit3/summary.json)包含两种诊断。

1. 将外部观测按选区中心分成八个方位，每次从曝光回归中排除一个方位，比较被排除样本上的加权绝对对数误差。基线为使用相同稳健权重迭代和截距先验的常量。红盘由 0.544 降至 0.400，鸡肉由 0.186 降至 0.164。深度、色调和候选权重固定，且同一批图参与开发，这只能检验这些照片上的条件拟合。
2. 保持外侧观测不变，强制选区内半球全开或把可见度三元组换成区内均值。完整方案与全开对照在红盘、鸡肉上的平均 RGB 绝对差为 5.74、4.30，与均值对照的差为 1.12、1.83。单独使用照明预测时跨界跳变反而更大。接触带与短程残差对去除轮廓贡献显著，不能把全部改善归给半球积分。

## 未解决的边缘

- 鸡肉选区外 2 px 内共 1,169 个像素，其中 393 个属于旧渲染器的修复范围，全部冻结。该带旧底图与解除旧投影的照片相比，RGB 平均绝对差为 9.62 个码值，第 95 百分位为 53.82。沿左侧和下缘仍能看到细线。按“外、外、内、内”四个连续像素统计，静态底图跨界亮度跳变均值由 4.09 降至 3.17，同一统计的二阶差由 7.47 升至 7.82。
- 在[鸡肉第 64 帧的 712 组四像素记录](../outputs/pickup_transfer_20261213/ambient_report1/chicken_fork.json)中，有 182 组的前两个像素恰好从未修复区进入旧修复区，这两个像素均在选区外。这 182 组的外部亮度跳变均值为 24.94，其中 79 组超过 20。内外接缝的平均亮度跳变虽然从 4.11 降至 3.18，外面一层的跳变仍在。
- 鸡肉向内至少 6 px 的高频及中频亮度均方根从 1.56、2.92 变为 2.41、5.27。可见材料对应值为 2.43、4.75。中频略强，暗红斑块也可能被误看成残留物。没有依据断言真实酱汁会如此分布。
- 香肠的同类静态四像素亮度跳变均值由 5.20 降至 1.33，二阶差由 5.85 降至 2.22。[控制末帧](../outputs/pickup_transfer_20261213/ambient_report1/sausage_fork.json)跨界亮度跳变从 5.17 降至 1.35。内区亮度第 5 至 95 百分位从 38.9 至 42.4 扩展到 16.8 至 35.8。前景遮挡与光学混合会留下细红边，尤其需要看[抬起初段](../outputs/pickup_transfer_20261213/ambient_control1/sausage_fork/f36.png)。
- 叉子和食物边缘使用原生 2 倍栅格标签控制可见性。原有运动模糊和点扩散仍会混合背景。为了维持前景像素不变，未对这些混合像素再作修补。

## 复现与历史

本地项目根目录下启用断言，使用 Python 3.13。下列名称留作复现示例，脚本按新建目录写入，复现时每次换一个目录名。渲染器开两个独立 CPU 进程，每进程数值库与 OpenCV 各限单线程。

~~~powershell
py -3.13 -Bu scripts/receiver_ambient_study.py ambientRepeat1 compare
py -3.13 -Bu scripts/receiver_ambient_audit.py static ambientRepeat1 ambient_repeat_static1
py -3.13 -Bu scripts/receiver_ambient_render.py ambientRepeat1 ambient_control901
py -3.13 -Bu scripts/receiver_ambient_audit.py controls ambient_control901 ambient_repeat_report1
~~~

[静态脚本](../scripts/receiver_ambient_study.py)复核六张原照片、深度与历史底图的哈希。[控制脚本](../scripts/receiver_ambient_render.py)从场景和原运动重新构建接收面，并与归档逐像素比对。控制输出位于 [ambient_control1](../outputs/pickup_transfer_20261213/ambient_control1/summary.json) 的各动作子目录。每组 `complete.json` 保留 `control_sha256`、`tool`、`relative_volume_error`、`mean_delta_l1` 和帧级记录，可供 `prepare_followup_layouts.py` 直接引用。`mean_delta_l1` 与 `delta_l1_source` 的基线为 `ray1`，`vs_bed` 单列相对 `bed_shift1` 的变化。[诊断脚本](../scripts/receiver_ambient_audit.py)独立重读三组控制、核对哈希与像素，并生成对照。

归档均在 `outputs/pickup_transfer_20261213/`，历史目录保留当时的脚本快照与运行记录。

- `ambient1` 展示原图、旧合成域和高度证据。`ambient2` 的红盘改善明显，但烤土豆出现暗斑，菠萝边缘变硬。`ambient3` 按未修复的真实接触观测控制权重。
- `ambient4` 产生细碎彩斑。`ambient5` 直接传播照明残差，使鸡肉中心出现偏亮的铜色。`ambient6` 对宽接触带直接求解曝光，改用加性纹理。`ambient_probe1` 仅对香肠试渲染 65 帧。
- [`ambient7` 的失败记录](../outputs/pickup_transfer_20261213/ambient7/run.log)保留了对纹理掩膜的错误假设。`exposed` 存储全部低高度样本，`trusted` 是色调筛选后的子集。`ambient8` 显式清零非可信样本后再做纹理卷积。
- `ambient9` 改为只用几何计算遮挡高度。`ambient10` 在采样时减去本地接收面高程，缓解外侧采样点被自身遮挡的问题。`ambient11` 按可见材料补充缺少的中尺度方差，并在观测权重中扣除四个拟合自由度。`ambient_views1` 保留部分方案在原尺寸下的比较。`ambient_audit1`、`ambient_audit2`、`ambient_audit3` 分别对应版本 8、10、11。

## LTX-2.5 实际输出

在西兰花和菠萝上，两版新控制的 65 帧 RGB 逐像素相同，故只对另外四例做三路比较。每例同一轨迹、条件文字、首帧和种子 11。将 f48–64 同一边界两侧的色差减去本地背景变化，按 8 位像素尺度报告。负数表示边界比附近更平缓，不表示出现了正确的底层食物。

| 开发照片 | 原底图 | 局部过渡 | 环境补全 |
|---|---:|---:|---:|
| 土豆角 | 0.364 | 0.658 | 0.931 |
| 烤土豆 | 19.989 | 20.403 | 20.238 |
| 酱汁鸡肉 | 0.033 | 0.064 | −0.202 |
| 香肠 | 0.136 | 0.357 | −0.061 |
| LTX 等权平均 | 5.130 | 5.370 | 5.226 |
| 同四例控制平均 | 8.015 | 6.100 | 4.837 |

在控制图上，环境补全的边界差较小。LTX 的四例平均未优于原底图。烤土豆的数值受到真实食物边缘影响很大。AI 在 f42 之后看到鸡肉底部出现一块更有颗粒感的棕斑，仍能看出它的轮廓。红盘靠食物的一侧更暗。两处均没有移走后的实拍真值。

[条件与结果摘要](../outputs/pickup_transfer_20261213/ambient_edges/ltx.json) · [固定原位抽帧](../outputs/pickup_transfer_20261213/ambient_edges/chicken_fork/crops.jpg)

## VACE 同一控制方法的另一组对照

Wan2.1 VACE 1.3B 使用同一开发照片、同一姿势、同一文字、种子 11、640 × 480、65 帧。只在已知问题明显的两条轨迹上补充环境底图。原底图取自 vace_ray 的转角组。与 LTX 的四例分母不同。

| f48–64 边界 / 邻域差 | 原底图 | 环境底图 |
| --- | ---: | ---: |
| 鸡肉 | 8.634 | 0.586 |
| 香肠 | −0.213 | −0.100 |
| 两例均值 | 4.210 | 0.243 |

AI 逐帧观察中，鸡肉到 f46 后的黑色接缝变浅，棕色区域仍可被认成酱汁或原来的肉。香肠 f42 起露出的红底从平涂变成明暗渐变，负差的绝对值没有随画面的变化而改善。没有取食后照片证明遮住的底色。改善最明显的是一条鸡肉的边界，不能推及所有材料。

[原始统计](../outputs/pickup_transfer_20261213/ambient_edges/vace.json) · [鸡肉](../outputs/pickup_transfer_20261213/parts/source_vace/chicken_fork/strip.jpg) · [香肠](../outputs/pickup_transfer_20261213/parts/source_vace/sausage_fork/strip.jpg)

