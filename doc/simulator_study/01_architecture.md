# 01 · 整体架构

> 本文讲清模拟器的**类继承关系、模块依赖、与 Habitat-Sim 的耦合方式**。

---

## 1. Habitat-Sim 基础回顾

模拟器构建在 [Habitat-Sim](https://github.com/facebookresearch/habitat-sim)（Facebook AI 的高性能具身 AI 仿真器）之上。理解三个核心概念即可读懂全部代码：

| 概念 | 类型 | 作用 |
|------|------|------|
| `SimulatorConfiguration` | backend 配置 | 指定场景 `.glb`、数据集配置 json、是否加载语义网格、是否开物理 |
| `AgentConfiguration` | 智能体配置 | 传感器规格（相机/音频）、动作空间、身高等 |
| `Simulator` | 仿真器实例 | 持有 agent、pathfinder（导航网格）、object manager（物体管理） |

`habitat_sim.Configuration(backend_cfg, [agent_cfg])` 把二者组合，传给 `Simulator(cfg)` 即得到可运行实例。

---

## 2. 类继承关系

```
habitat_sim.Simulator                     (第三方基类)
        ▲
        │ 继承
        │
MultisensorySimulator                      multisensory_simulator.py
        ▲   (核心：物体注入 + 导航 + 音频 + 顶视图)
        │
        ├──────────────┬────────────────┬─────────────────┐
        │              │                │                 │
   GridSampler    GridSampler      GridSampler        GrapeObject
 (grid_sampler) (feature_extr.) (semantic_extr.)   (grape_object)
   点云采集        实例特征提取      2D GT 分割导出      物理抓取/放置
```

> ⚠️ 注意：`grid_sampler.py`、`feature_extractor.py`、`semantic_extractor.py` 中**都定义了一个叫 `GridSampler` 的类**，
> 但它们是三份**互不相同**的实现（分别面向"点云 / 实例特征 / GT 分割"三个目的）。
> 这是历史演化造成的同名分叉，使用时需明确 import 的是哪一个文件，详见 [`06_issues_and_improvements.md`](06_issues_and_improvements.md)。

另有独立的 `GridBuilder`（[`build_grid.py`](../../simulator/build_grid.py:8)）也继承 `habitat_sim.Simulator`，但**不经过** `MultisensorySimulator`，只为生成网格点。

---

## 3. 核心类：MultisensorySimulator

文件：[`multisensory_simulator.py`](../../simulator/multisensory_simulator.py:23)

### 3.1 初始化做了什么

```python
class MultisensorySimulator(habitat_sim.Simulator):
    def __init__(self, conf, new_objs=None):
        super().__init__(conf)
        self._sim = self            # ← 关键：伪装成 habitat.core.simulator.Simulator
        self.new_objs = new_objs
        if self.new_objs is not None:
            # 给每个新物体分配 semantic_id = 10000 + count
            self._place_objs()      # 缩放/定位/设物理类型
        assert len(self.agents) == 1
        self.observations = [self.get_sensor_observations()]
```

要点：
1. **`self._sim = self`（[行 27](../../simulator/multisensory_simulator.py:27)）**：Habitat 的高层任务工具（如 `ShortestPathFollower`）期望一个带 `_sim` 属性的对象。这里让 `MultisensorySimulator` 自己同时扮演"底层 sim"和"高层 sim"两个角色，从而无需真正实例化 `habitat.Env` 就能用导航工具。
2. **语义 id 约定**：新注入物体的 `semantic_id` 从 `10000` 起编号，用于和 HM3D 原生语义 id 区分（原生 id 一般 < 10000）。下游抠图时正是用 `semantic >= 10000` 判定"新物体"。
3. **observations 列表**：把每一步的传感器观测累积进 `self.observations`，供导航视频生成与音频卷积使用。

### 3.2 关键方法分组

| 分组 | 方法 | 说明 |
|------|------|------|
| 物体注入 | [`_place_objs()`](../../simulator/multisensory_simulator.py:47) | 创建模板→测包围盒→按 bbox 高度算缩放→定位→设 STATIC/DYNAMIC |
| 导航网格 | [`update_navmesh()`](../../simulator/multisensory_simulator.py:88) | 把 STATIC 物体并入 NavMesh 重算（当前默认关闭） |
| 音频 | [`set_audio_source()`](../../simulator/multisensory_simulator.py:97) / [`calculate_audio()`](../../simulator/multisensory_simulator.py:165) / [`set_material_file()`](../../simulator/multisensory_simulator.py:187) | 设音源、RIR 卷积、设材质 |
| 顶视图 | [`show_top_down_map()`](../../simulator/multisensory_simulator.py:101) / [`_convert_points_to_topdown()`](../../simulator/multisensory_simulator.py:118) | 调试用 2D 俯视可视化 |
| 路径规划 | [`_path_planning()`](../../simulator/multisensory_simulator.py:129) / [`move_agent_to_target()`](../../simulator/multisensory_simulator.py:139) | A* 最短路 + ShortestPathFollower 逐步执行 |
| 属性 | [`agent_loc`](../../simulator/multisensory_simulator.py:191) / [`agent_rot`](../../simulator/multisensory_simulator.py:195) / [`agent_actions`](../../simulator/multisensory_simulator.py:199) | agent 位姿/动作空间快捷访问 |

---

## 4. 模块依赖图

```
                       ┌────────────────────┐
                       │   utils/config.py   │  路径常量 + sim_conf()
                       └─────────┬──────────┘
                                 │ 被所有模块引用
        ┌────────────────────────┼─────────────────────────┐
        ▼                        ▼                          ▼
build_grid.py        multisensory_simulator.py    utils/dataset_interface.py
 (GridBuilder)              (核心基类)             (HM3D/Objaverse/ObjectFolder/AudioSet)
                                 ▲                          ▲
        ┌────────────────────────┼──────────────┐          │
        ▼                        ▼              ▼          │
 grid_sampler.py       feature_extractor.py  grape_object.py
        │                        │                          │
        ▼                        ▼                          │
 utils/reconstruct3d.py  model.feature_encoder              │
 (Reconstruct3D 点云)     (LlaVa_Encoder, ⚠ 仓库缺失)        │
        └────────────────────────┴──────────────────────────┘
```

外部第三方依赖（需在 Linux/CUDA 环境装齐）：

- `habitat_sim` + `habitat`（含 sound-spaces 的 RLR-Audio-Propagation 音频后端）
- `quaternion`（numpy-quaternion，**import 顺序敏感**，注释里反复强调"删掉会 invalid pointer"）
- `magnum` / `mn`（Habitat 的几何/数学库）
- `open3d`（点云裁剪）、`librosa`（音频）、`scipy.signal.fftconvolve`（RIR 卷积）
- `objaverse`（在线物体下载）、`pandas`（ObjectFolder/AudioSet 元数据）
- `cv2` / `PIL` / `moviepy`（图像与视频）

---

## 5. 为什么这样设计（设计意图解读）

1. **继承而非组合**：直接 `class X(habitat_sim.Simulator)` 让子类可以无缝调用 `self.step()`、`self.pathfinder`、`self.get_sensor_observations()`，把"多感官采集逻辑"贴着仿真器内核写，省去包装层。
2. **`_sim=self` 的取巧**：避免引入完整 `habitat.Env`（那需要 task/dataset 配置），只借用其导航跟随器。代价是耦合度高、可读性差。
3. **三份 GridSampler 分叉**：点云、实例特征、GT 分割三种产物的扫描循环骨架相同（6 向环视），但中间处理不同，作者直接复制类体改中段，没有抽象出公共基类——这是可重构点。

---

下一篇：[`02_data_pipeline.md`](02_data_pipeline.md) 详解端到端数据流水线。
