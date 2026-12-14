# 从一份三维取食计划到一段可复用的视频条件

单例入口 `scripts/one_pickup.py` 从已有的场景重建和入场动作出发，解出夹稳之后的转动与时间分配，按遮挡关系计算原位被露出的颜色，输出 65 帧控制。运行时不用模型权重、成片、目标终帧、菜名、样例编号或实验名单。请用新的输出路径。断言失败的运行应保留原目录和报错。

## 直接运行三个样例

将 `pickup_cpu.zip` 解压到短路径。Windows 测试环境为 Python 3.13，依赖版本见 `requirements.txt`。FFmpeg 需在 PATH 中且支持 libx264rgb。打开 PowerShell，进入解压后的根目录。

~~~powershell
py -3.13 -m pip install -r requirements.txt
New-Item -ItemType Directory -Path jit
$env:NUMBA_CACHE_DIR = (Resolve-Path jit).Path
py -3.13 -B scripts/one_pickup.py samples/fork/scene samples/fork/motion clock.json result_fork
py -3.13 -B scripts/one_pickup.py samples/chopsticks/scene samples/chopsticks/motion clock.json result_chopsticks
py -3.13 -B scripts/one_pickup.py samples/spoon/scene samples/spoon/motion clock.json result_spoon
~~~

Linux 环境下将缓存与结果放在可写工作区。实验室只向 space0 写入所有程序输出、日志和缓存，勿直接在 SSD 数据目录执行。请使用已安装依赖的解释器，命令中的 `$PWD` 应在 space0 下。

~~~bash
mkdir jit
export NUMBA_CACHE_DIR="$PWD/jit" TMPDIR="$PWD/jit" XDG_CACHE_HOME="$PWD/jit"
python -B scripts/one_pickup.py samples/fork/scene samples/fork/motion clock.json result_fork
~~~

仓库内相同的时钟文件在 `outputs/pickup_transfer_20261213/beat3/clock.json`，数据包把它原样复制为根目录的 `clock.json`。它是按开发数据固定的 12 个时间系数及其拟合记录。运行时校验 SHA-256，并针对每条路径重新限制手部和负载的速度、加速度和急动度。它不使用运行目标的人工动作标注。

## 四个输入

1. `scene` 中的 `scene.npz` 含原图、选区、深度、内参、盘面、盘宽及邻食距离。`surface.npz` 是被取物的三维网格。`identity.json` 锁定这两个文件。三份样例是土豆角、西兰花和菠萝。
2. `motion` 是已规划的接触动作，包含 `request.json`、`withdraw.json`、`complete.json`、`motion.npz` 与 `control.npz`。取食动作必须为 65 帧的原始弧线路径，f28 至 f30 已完成接触并静止，f30 开始转移，原动作 f60 到达。新计划沿用 f0–28 的实际进场控制，重新求解并光栅化 f29–64。筷夹样例从已重新选定的接触点开始，勺托样例从满足落座条件的方案开始。此入口不负责在杂乱餐盘上寻找这些初始动作。
3. `clock.json` 为上述公共节奏参数。所有样例用同一份。
4. 一个全新目录。Numba 缓存目录需先创建并设置，路径长度应小于 140 个字符，以免 Windows 下编译器的临时文件名过长。

若要从新照片建立候选输入，可以在同一环境用以下两步。准备 640 × 480 的 `photo.png`、整件目标二值图 `target.png`、可见盘面二值图 `plate.png` 和 `camera.npz`。相机文件需包含正深度 `depth`（480 × 640）、3 × 3 内参 `K`、盘宽估计 `plate_span_px`。目标是一个连通体，与可见盘面样本无重叠。没有这些观测时不能从一张 RGB 自动推断准确底面。

~~~bash
python -B scripts/build_pickup_rgbd.py rgbd scene
python -B scripts/run_joint_pickup.py scene fork motion
python -B scripts/one_pickup.py scene motion clock.json result
~~~

取法可选 fork、chopsticks、spoon。以上后两步分别可能因碰撞、支撑不足、找不到下降方向、轮廓超出画面或时钟不合格而停下。第一轮 6 张开发照片的 18 种餐具组合存在拒绝规划的情况。样例命令验证的是后半程可复现，未承诺每个新场景都能通过初始规划。

## 取走和露出使用同一个实体

- 将相机射线上食物上下表面的投影分离作为深度误差放大项，再把起伏顶面和拟合平面之间的投影差当作需要保留的形状信息。转角取两项归一化收益相交的位置。该交点必须存在且通过接触、画框、离盘与路径约束。
- 令运动相位为 s，拟合时钟为 F。新的归一化时间为 `(1−η)s + η F⁻¹(s)`。按各条路径的手部与负载运动预算求 η。夹稳后餐具与食物共用同一个时间映射与刚体变换，筷夹已有的形变保持不变。
- 逐帧重算前后遮挡。只有属于原目标且当前没有餐具或负载遮挡的像素，才使用接收面重建值。纹理、反射、接触阴影和曝光时间积分均发生在控制生成阶段。

## 输出与接入

`control.npz` 是无损的原始接口。沿帧轴累计异或恢复 RGB，`labels` 中 0 为场景，1 为负载，2 为餐具。首帧通过标签定位原始目标。

~~~python
import numpy as np
c = np.load("result_fork/control.npz", allow_pickle=False)
rgb = np.bitwise_xor.accumulate(c["xor"], axis=0)
labels = c["labels"]
assert rgb.shape == (65, 480, 640, 3) and rgb.dtype == np.uint8
assert labels.shape == (65, 480, 640) and labels.dtype == np.uint8
~~~

`layout.mp4` 为与 RGB 逐字节一致的无损布局，24 fps，供支持布局输入的程序解码。部分浏览器不能直接播放这种 RGB 编码。`compare.jpg` 比较入场后四个时刻。`motion.npz` 保存 65 帧相机坐标变换。完整运行记录在 `complete.json`，包含几何残差、实际改动面积、局部和全图 L1。光照与侧面采样次数包括计算遮挡的调用和曝光子采样，不能当作最终画面的唯一像素数。

实验中 LTX-2.5 的布局适配器在 768 × 576 运行，VACE 在 640 × 480 接收视频条件。两者所用的场景与控制来自同一套计算，输入格式与模型分辨率各自适配。本包只负责控制生成。它不能使一个没有条件输入通道的视频模型自动读懂轨迹。

## 复现边界

在当前 Windows 环境分别将三组输入复制到没有类别信息的目录后运行，与批量版联合控制逐帧对照。三组共 195 帧 RGB 差值均为 0，标签差异为 0，餐具和食物位姿最大元素差均为 0。原批量对照的两条筷夹以 grid1 为旧端，这里输入的是改进后的夹点，故此处相对输入的像素改变量与成片对照的两端差异不共用分母。

最初运行时 Numba 的缓存临时路径超过 Windows 长度限制。后续曾在调用渲染器之前检查光照累计采样数，触发断言。已显式使用短缓存路径并移到渲染完成后读取计数。没有放松几何阈值或改写历史输出。
