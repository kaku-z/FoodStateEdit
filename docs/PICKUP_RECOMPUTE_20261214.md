# 复算指定位置的变化和可见位移

打开网页无需安装环境。这个子目录专供希望从原始生成视频重新得到主表数字的读者。脚本不需要联网、显卡、模型权重或实验室路径。完整解压后请保留相邻的 `streams` 目录。

运行环境为 Python 3.13、NumPy 2.2.5、OpenCV Python 4.13.0.92。请在 `reproduce` 目录运行，最后一个参数是一个尚未创建的输出目录。

```sh
python -m pip install -r requirements.txt
python -B read_sites.py recomputed
```

程序先匹配每段原片和每份跟踪文件的 SHA-256，再完整解码视频。它从解码帧和跟踪数组重新算数，写出 `clips.csv`、`levels.csv` 和 `effects.csv`，最后才打开 `expected_*.csv` 逐项核对。不要用 `python -O` 关闭断言。若更换解码库或平台导致结果不同，请保留实际输出与报错信息。

- `manifest.csv` 列出 406 个视频 ID、组别、动作、照片、目标位置编号、提示词和两个文件校验和。每个 ID 对应 `../streams/ID.mp4` 与 `tracks/ID.npz`。首帧、视频与 75 个查询点的坐标以零为起点。三处各有 9 个查询点，其余 48 个用于诊断画面平移。
- 原片中 H3 保留 124 帧，其余模型 65 帧。读取时将 H3 的进度均匀映射至 65 个时刻，舍入至最近原帧。空间坐标均为 640 × 480。半径 10 的三个圆盘在实验前确定。每个圆盘含 317 个像素，全部时间窗指统一后的时间位置。
- 每处 `d_site` 是第 55–64 帧相对该片首帧的平均 RGB 绝对变化。每处 `m_site` 是可见点相对首帧的位移长度之和除以固定的 90。不可见点贡献零，不能据此断定该点静止。原始轨迹与可见性从离线 CoTracker3 保存，复算不重跑跟踪网络。
- `d` 和 `m` 用选中处减去另两处平均。`d_first` 与 `m_first` 各要求选中处严格大于另外两处。无指定目标的 4 个 `neutral` 请求只保留三个位置的读数，不计算目标优势。
- 主表是 10 个可行动作 × 3 种输入 × 共 5 个模型内种子，共 150 段。LTX 有三个种子，Wan2.1 有两个。`image` 只有照片和提示，`flat` 使用同一路径的平面，`full` 携带三维实体。另有原生模型、换目标、控制格式、姿态、时间和源区实验，它们不重复计入主表。
- 统计先按动作对种子平均，再对同照片的动作平均，最后六张照片等权。计数直接按视频相加。配对差逐个动作和种子相减，再按同样顺序汇总。穷举六张开发照片的 46,656 个有放回有序重采样，取 2.5% 和 97.5% 分位数。区间描述更换场景权重的影响。

这段脚本复算的是两个位置读数及其对照。它不复现视频推理、跟踪器训练、受控几何投影和真人判断。即使目标位置变化或位移排第一，餐具遮挡、邻物受影响或跟踪到另一物体也可能造成同样的读数。

## Reproducing the primary comparisons

Extract the whole archive and run the two commands above from this directory. The script checks each video and track digest, decodes all 406 original clips, recomputes both three-site readouts, and writes the six primary conditions and twelve paired contrasts. It then compares the new values with the archived tables. The last argument must be a new directory. Do not disable assertions.

The NPZ files contain the initial query coordinates, floating-point tracks and Boolean visibility returned by offline CoTracker3. The tracker is held fixed. No GPU is required. The two maxima count location responses. They cannot establish food identity, naturalness, or success on previously unseen images.

## 复用取食运动输入

`../conditions` 保存四个视频接口共用的十三套三维动作控制图，首帧是各自的输入照片。这里保存的是进入后端缩放、重排时间和编码之前的精确 RGB 字节。它们单独存放，`../streams` 中的原始生成视频未叠加餐具、背景或标记。

在 `conditions` 内运行以下命令即可核验 845 个输入帧，再导出一段供其他实验读取。请保留原始目录结构，使用尚不存在的输出文件。

```sh
python -B read_plan.py
python -B read_plan.py upper upper.npy
```

`upper.npy` 的形状为 `[65, 480, 640, 3]`，类型为 uint8，颜色按 RGB 排列。其余名称见 `manifest.json`。三处同盘的动作分别用 `lower_left`、`upper`、`lower_right`，对应有位置提示词的共同条件。另十项对应主实验的 full。每张原图的确切点位见 `read_sites.py`，各个模型所用英文提示词见 `reproduce/manifest.csv`。

To verify the thirteen common RGB plans, run `python -B read_plan.py` in `conditions`. Use `python -B read_plan.py upper upper.npy` to save a 65-frame THWC byte array with the original input as frame zero. The arrays precede each model's own spatial and temporal transforms. The ten action names select the Solid condition. The three locations select the explicit location prompt with its corresponding 3D motion. The raw output videos remain separate.
