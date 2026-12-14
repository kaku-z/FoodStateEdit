# 三张开发照片的本地发布命令

在 `paper_release` 根目录运行一次。沿用已有的 Python 3.13 环境、FFmpeg 和 Windows 微软雅黑字体。

```powershell
py -3.13 -u scripts/publish_panel_set.py
```

所有路径均相对 `outputs/pickup_contact_20261213/`。先放齐 16 条 VACE 原片及回执，目录为 `a100/<arm>/with_<arm>/<case>/<seed>/`，每条需有 `raw.mp4` 和 `complete.json`。种子均为 11、23。两组 panel 的 `with_<arm>/settings.json` 供配准读取。

| 分组 | 照片 | 原片数 |
| --- | --- | ---: |
| `panel24`、`panel_surface24` | 叉取土豆、筷夹西兰花、勺取菠萝 | 6 + 6 |
| `roll24`、`roll_surface24` | 筷夹西兰花 | 2 + 2 |

主表按 `motion_lab/data.js` 的 10 组 VACE 顺序，续接 `lift_compare/clips.csv` 的 5 组与两组 panel。驱动重新计算 `seq_all`（102 条），复用 `ltx_all`（21 条）。`seq_wrist` 另算西兰花的 10 条对照。配准 `align_final` 从各组设置读取父控制。阴影 `shadow_extended` 采用双时刻 `paired`。

输出入口为 `showcase/index.html`，含转腕补充对照。独立并排片为 `final_pair.mp4`，左侧 `old640`，右侧 `panel_surface24`。已有同名目标、缺少原片或回执会在第一步计算前停止。子命令失败会直接报错并保留当次产物，不自动覆盖或清理。
