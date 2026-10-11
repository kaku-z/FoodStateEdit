# v7 同图对照

四张已观察的开发照片，固定种子 11、23。每张保留原图、40 步参考和 v7 标准模式结果。此处复用几何，不用于端到端速度比较。

对照图每行一个种子，左为完整采样参考，右为 v7 标准。照片来自 FoodSeg103；couscous 的运行 ID 对应 foodseg_152。

## Couscous · 舀取

[原图](f4f9974d03abf29f/before.png) · [策略](f4f9974d03abf29f/policy.json) · [诊断](f4f9974d03abf29f/measurements.json)

![Couscous · 舀取：左完整采样，右标准采样](f4f9974d03abf29f/comparison.jpg)

原尺寸：[参考 11](f4f9974d03abf29f/full_11.png) / [标准 11](f4f9974d03abf29f/balanced_11.png) / [参考 23](f4f9974d03abf29f/full_23.png) / [标准 23](f4f9974d03abf29f/balanced_23.png)

## Bacon · 边缘切取

[原图](foodseg_399/before.png) · [策略](foodseg_399/policy.json) · [诊断](foodseg_399/measurements.json)

![Bacon · 边缘切取：左完整采样，右标准采样](foodseg_399/comparison.jpg)

原尺寸：[参考 11](foodseg_399/full_11.png) / [标准 11](foodseg_399/balanced_11.png) / [参考 23](foodseg_399/full_23.png) / [标准 23](foodseg_399/balanced_23.png)

## Fried dumpling · 边缘切取

[原图](foodseg_164/before.png) · [策略](foodseg_164/policy.json) · [诊断](foodseg_164/measurements.json)

![Fried dumpling · 边缘切取：左完整采样，右标准采样](foodseg_164/comparison.jpg)

原尺寸：[参考 11](foodseg_164/full_11.png) / [标准 11](foodseg_164/balanced_11.png) / [参考 23](foodseg_164/full_23.png) / [标准 23](foodseg_164/balanced_23.png)

## Beef stew · 整件取走

[原图](foodseg_487/before.png) · [策略](foodseg_487/policy.json) · [诊断](foodseg_487/measurements.json)

![Beef stew · 整件取走：左完整采样，右标准采样](foodseg_487/comparison.jpg)

原尺寸：[参考 11](foodseg_487/full_11.png) / [标准 11](foodseg_487/balanced_11.png) / [参考 23](foodseg_487/full_23.png) / [标准 23](foodseg_487/balanced_23.png)

当前没有独立盲评或真实取食后照片。原有缺口与切面问题仍存在；煎饺和牛肉的类别确认有诊断标记，不能将本组写成全批视觉合格。

[完整批次与端到端实测](../README.md) · [机器可读记录](../algorithm_v7_report.json)
