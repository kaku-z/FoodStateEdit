# FoodStateEdit 取食几何与模型输入

六张开发照片，11 对动作，old 为原始抬起，ray 为优化转向。每对从同一件食物和同一把餐具开始，第 0 至 30 帧的输入 RGB 完全相同。这里存的是生成前的控制。成片在展示包中。

解压后使用 Python 3.11 或更新版本和 NumPy。下面的命令还需要 opencv-python，用于核验 LTX 的同一缩放。输出文件须为新文件。学校服务器只向自己的 space0 写入。

~~~bash
python -B read_pickup_signals.py potato_fork old old_signals.npz
python -B read_pickup_signals.py potato_fork ray ray_signals.npz
~~~

也可直接读取，第一步只依赖 NumPy。

~~~python
from pathlib import Path
from read_pickup_signals import signals
s = signals(Path("."), "pineapple_chopsticks", "ray")
first = s["rgb"][0]
control = s["rgb"]
~~~

- plans.json 给出全部案例名、提示词和校验值。alignment.json 记录 11 组输入之间的像素变化和 LTX 颜色流复现检查。
- rgb 为 65×480×640×3 的 uint8 RGB，24 fps。VACE 直接使用这组画面作为源视频，仍需要按模型配置提供掩码、参考图和文字。ltx_rgb 将其按原流程缩放到 768×576，逐字节比对原始无损布局视频解码出来的 RGB。
- labels 为当前可见标签，0 其他像素，1 被取食物，2 餐具。uncovered 只表示原目标内此刻没有被餐具和被取实体遮挡。它不能说明底层材质正确，也不能判断生成器有没有画回原物。
- food_camera 和 utensil_camera 给出相机坐标系下的逐帧三维顶点。各自的 faces 为零基三角形下标。K 对应 640×480，按 [X,Y,Z] 右乘 K 的转置，除以末分量得到屏幕坐标，像素中心为 (x+0.5,y+0.5)。空间尺度取自单目估计，不能作为实测毫米数。geometry.npz 内另存 plate_width。
- attached 为规划器挂接标志。这里从 f30 开始，较早机位重排和时间优化实验未混入。
- 只复用了条件接口。下游模型须支持相应控制方式，纯文字生成接口无法直接使用这些数组。权重和源项目环境不在本包内。
