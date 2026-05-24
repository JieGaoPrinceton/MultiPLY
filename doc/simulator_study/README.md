# MultiPLY 多感官模拟器（Multisensory Simulator）专题研究

> 本目录是对 MultiPLY 项目中 [`simulator/`](../../simulator) 模块的**深入专题研究**。
> 目标：彻底说清这套模拟器"是什么、怎么搭、数据怎么流、坐标怎么算、各感官如何接入、有哪些坑与改进点"，
> 为后续在 Apple M2 / 云端复现与改造（见 [`../../AppleM2/Plan.md`](../../AppleM2/Plan.md)）提供权威参考。

---

## 0. 一句话定位

MultiPLY 的模拟器是一套**基于 Habitat-Sim 的具身多感官（视觉 / 深度 / 语义 / 听觉 / 触觉 / 温度）数据采集引擎**：
它把真实扫描的 **HM3D 室内场景**与可交互的 **Objaverse / ObjectFolder 物体**组合进同一个物理世界，
让一个智能体在网格点上"环视扫描"，产出**带语义的彩色点云 + 每个物体实例的多模态特征**，
最终喂给下游的 LLaVA 多感官语言模型训练。

---

## 1. 文档导航

| 文档 | 内容 |
|------|------|
| [`README.md`](README.md) | 本文件：总览、定位、导航、快速结论 |
| [`01_architecture.md`](01_architecture.md) | 整体架构：类继承关系、模块依赖、Habitat-Sim 基础 |
| [`02_data_pipeline.md`](02_data_pipeline.md) | 端到端数据流水线：从场景 → 网格 → 扫描 → 点云 / 特征 |
| [`03_sensors_and_modalities.md`](03_sensors_and_modalities.md) | 六大感官如何建模：视觉/深度/语义/音频/触觉/温度 |
| [`04_geometry_and_coordinates.md`](04_geometry_and_coordinates.md) | 坐标系、四元数、深度反投影、点云重建与体素下采样 |
| [`05_datasets_and_assets.md`](05_datasets_and_assets.md) | 资产体系：HM3D / Objaverse / ObjectFolder / AudioSet |
| [`06_issues_and_improvements.md`](06_issues_and_improvements.md) | 已发现的 Bug、设计缺陷、平台移植与改进建议 |

---

## 2. 模块文件清单（research 对象）

研究覆盖 [`simulator/`](../../simulator) 下全部源文件：

```
simulator/
├── multisensory_simulator.py   # ★ 核心：MultisensorySimulator（继承 habitat_sim.Simulator）
├── build_grid.py               # 阶段①：从导航网格生成采样网格点 grid_points.npy
├── grid_sampler.py             # 阶段②：环视扫描 → 带语义彩色点云
├── feature_extractor.py        # 阶段③：环视扫描 → 每实例 LLaVA 视觉特征 feature_dict
├── semantic_extractor.py       # 变体：扫描并导出 2D GT 分割图（image/depth/cropped）
├── grape_object.py             # 物理交互：抓取/放置可动物体（fetch/drop）
└── utils/
    ├── config.py               # 路径常量 + sim_conf() 传感器/场景配置工厂
    ├── dataset_interface.py     # HM3D / AudioSet / Objaverse / ObjectFolder 数据接口
    └── reconstruct3d.py         # Reconstruct3D：深度图→点云、体素下采样、裁剪
```

> 注：项目根目录与 [`AppleM2/project/simulator/`](../../AppleM2/project/simulator) 下存在同名拷贝；
> `feature_extractor.py` / `semantic_extractor.py` 用相对 import（`from multisensory_simulator import ...`），
> 而 `grid_sampler.py` / `grape_object.py` 用包 import（`from simulator.multisensory_simulator import ...`），
> 这一不一致是已知坑，详见 [`06_issues_and_improvements.md`](06_issues_and_improvements.md)。

---

## 3. 三阶段数据流（快速结论）

```
┌─────────────┐   build_grid.py    ┌──────────────┐   grid_sampler.py    ┌────────────────────┐
│  HM3D 场景   │ ─────────────────→ │ grid_points  │ ───────────────────→ │ 带语义彩色点云 .npy │
│ (.glb+语义)  │  导航网格顶点去重    │   .npy       │  6 向环视+深度反投影   │ (x,z,y,r,g,b,sem)  │
└─────────────┘                    └──────────────┘                      └────────────────────┘
                                          │  feature_extractor.py
                                          │  6 向环视 + 按语义抠图 + LLaVA 编码
                                          ▼
                                   ┌────────────────────────────┐
                                   │ feature_dict: {实例id: 特征} │  → 下游 LLaVA 训练
                                   └────────────────────────────┘
```

1. **阶段①（建网格）** [`build_grid.py`](../../simulator/build_grid.py:21)：取最大可导航岛屿的 NavMesh 顶点，去重存为 `grid_points.npy`。
2. **阶段②（采点云）** [`grid_sampler.py`](../../simulator/grid_sampler.py:51)：在每个可导航网格点做 6 向（左 0/90/180/270 + 上 + 下）环视，
   把 RGB+深度+语义反投影成世界坐标点，拼接为带语义的彩色点云。
3. **阶段③（提特征）** [`feature_extractor.py`](../../simulator/feature_extractor.py:52)：同样环视，但按语义 id 把每个物体实例抠出来，
   用 `LlaVa_Encoder` 编码成视觉特征，聚合成 `feature_dict`。

---

## 4. 关键结论速览

- **基座**：`MultisensorySimulator` 直接继承 [`habitat_sim.Simulator`](../../simulator/multisensory_simulator.py:23)，
  并"伪装"成 `habitat.core.simulator.Simulator`（`self._sim = self`），以复用 Habitat 的 `ShortestPathFollower` 导航。
- **传感器**：在 [`sim_conf()`](../../simulator/utils/config.py:29) 一次性配置 RGBA / Depth / Semantic（720×720 PINHOLE）+ 可选 Binaural 音频。
- **新物体注入**：[`_place_objs()`](../../simulator/multisensory_simulator.py:47) 按 bbox 自动缩放、定位、设语义 id（≥10000）、设物理类型（STATIC/DYNAMIC）。
- **听觉**：基于 RLR-Audio-Propagation 的 RIR（房间脉冲响应）+ 源音频做 `fftconvolve` 卷积，得到双耳空间音频。
- **触觉/温度**：不在几何模拟里实时算，而是通过 **ObjectFolder（敲击声/材质）** 与 **bbox 温度标注**在资产层注入。
- **坐标坑**：HM3D 用 `(x,z,y)`，外部 bbox 常用 `(x,y,z)`，代码里反复手动 swap（详见 [`04`](04_geometry_and_coordinates.md)）。

---

## 5. 与 AppleM2 工作流的关系

- 模拟器（含 habitat-sim + sound-spaces 音频版）**难以在 M2 上编译/无音频后端**，因此整条采集链路规划放在**云端 Linux**（见 [`../../AppleM2/Plan.md`](../../AppleM2/Plan.md) P6）。
- 本地 M2 仅消费模拟器产物（`feature_dict` / 点云 / 问答数据）做小规模逻辑 debug。
- 下游 `LlaVa_Encoder`（[`feature_extractor.py`](../../simulator/feature_extractor.py:14) 依赖 `model.feature_encoder`）尚未在仓库中提供，需在云端补齐（AppleM2 P6 待办）。
