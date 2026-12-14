# 从一个点击到第一口动作

本包可在 CPU 上从 6 份已保存的真实模型观测重建选区、网格和控制视频。需自行安装 Python、依赖和带 libx264rgb 的 FFmpeg。构建命令不会读取旧的标注轮廓或之前的动作。对新照片，首次分割和深度估计需要实验室已有的 GPU 环境及权重。包里不含模型权重或视频生成器。

## 在 Windows 上重放烤土豆

解压到短路径，进入解压后的目录。在 PowerShell 中用未占用的输出目录运行。Python 3.13。

~~~powershell
py -3.13 -m pip install -r requirements.txt
New-Item -ItemType Directory -Path jit
$env:NUMBA_CACHE_DIR=(Resolve-Path jit).Path
py -3.13 -B scripts/sam_scene.py click_inputs click_observations s04 roast
py -3.13 -B scripts/run_joint_pickup.py roast/scene fork motion
py -3.13 -B scripts/one_pickup.py roast/scene motion clock.json optimized
~~~

先看 `roast/measurement/target.png`。白色区域是选中的单件食物，`plate.png` 的白色则是盘面测量点。新规则用 SAM3 点候选和 food 提示的一致性给三个候选排序。s01–s06 分别为土豆角、西兰花、菠萝、烤土豆、酱汁鸡肉和香肠。中心位置是用先前指定区域模拟的一次理想点击。六个样本的重建摘要在 `expected` 中，只供事后核对。运动程序还支持 spoon 和 chopsticks，三维接触、碰撞等条件不满足时会明确失败，不能把这些组合都当成可用。

`motion/control.npz` 保存 65 帧接触、取食与抬升控制。最后的 `optimized/layout.mp4` 是 640 × 480、24 fps 的三维控制。成片还需将原照片和控制交给相应的视频模型。观察记录与原视频的入口见研究目录中的 SAM_SELECTION_20261214.md。

## 使用新照片

准备 4:3 的单帧照片。取一个落在目标内部的原图像素，按相片正向显示、左上角为 (0,0)，例如 (420,310)。请根据照片实际修改坐标。

~~~powershell
py -3.13 -B scripts/sam_point.py my_photo.png 420 310 new_click
~~~

将生成的 `new_click` 放到 gp36 的 `/host/space0/guo-z/tf-ufi/pickup_contact_20261213/` 下，文件夹名称应未被使用。该实验目录已配置 `pickup_space0.sh`、`click_space0.sh`、`observe_click_scene.py`，同一时间只启动一项推理任务。进入该目录，在空闲卡上运行以下命令。缓存、日志、临时文件和输出都写在 space0。

~~~bash
bash click_space0.sh observe_click_scene.py new_click new_observation
~~~

把 new_observation 连同原来的 new_click 放回本机工作目录后，重建命令改为

~~~powershell
py -3.13 -B scripts/sam_scene.py new_click new_observation point my_scene
~~~

这里的单一前提是分割能找到含点击的独立食物、足够可见的盘面和有效深度。此方法按整件固体建模，未经验证的情形包括从松散米饭中任意舀取、流体、切割和缠绕面条。输入格式、运行设备和权重位置以实验环境为准。
