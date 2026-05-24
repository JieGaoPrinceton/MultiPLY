# 02 · 端到端数据流水线

> 本文按"运行顺序"完整追踪：从一个 HM3D 场景到下游可训练的多模态特征，中间每一步的输入、处理、产物。

---

## 0. 流水线全景

```
[场景资产]            [阶段①]            [阶段②/③]                [下游]
HM3D .glb + 语义  →  build_grid.py  →  grid_sampler.py     →  带语义彩色点云 .npy
+ 注入物体(Objaverse/  生成网格点      feature_extractor.py  →  feature_dict (实例特征)
  ObjectFolder)        grid_points.npy semantic_extractor.py →  2D GT 分割图
```

三个阶段共享同一套"6 向环视"扫描骨架，区别在中段处理与产物。

---

## 1. 阶段①：构建采样网格（build_grid.py）

入口：[`GridBuilder.build_grids_if_not_exist()`](../../simulator/build_grid.py:21)

### 输入
- HM3D 场景目录：`data/hm3d/<scene>/<id>.basis.glb` + `hm3d_annotated_train_basis.scene_dataset_config.json`
- 配置：`load_semantic_mesh=True`，`enable_physics=False`

### 处理
```python
_num   = self.pathfinder.num_islands                       # 导航网格分成多少个连通"岛"
_area  = [self.pathfinder.island_area(x) for x in range(_num)]
_idx   = _area.index(max(_area))                            # 取面积最大的岛（主活动区）
vertices = self.pathfinder.build_navmesh_vertices(_idx)     # 该岛的 NavMesh 三角网顶点
unique_vertices = np.unique(vertices, axis=0)              # 去重
```

### 产物
- `data/sampled_data/<scene>/grid_points.npy`：可导航区域的网格点集合（世界坐标，HM3D 的 `(x,z,y)`）。

### 设计意图
NavMesh 顶点天然落在"可站立可行走"的几何面上，直接拿它当采样点，既保证可达性，又免去手工铺格点。
`np.unique` 去重避免相邻三角形共享顶点造成重复采样。

> 批处理：`__main__` 遍历 `HM3D_DIR` 下所有场景目录逐个建网格（[行 38-41](../../simulator/build_grid.py:38)）。

---

## 2. 阶段②：点云采集（grid_sampler.py）

入口：[`GridSampler.scan_scene()`](../../simulator/grid_sampler.py:51)

### 2.1 初始化扩展
- 加载 `grid_points.npy`。
- 若指定 `rooms`，用 [`HM3D.load_room`](../../simulator/utils/dataset_interface.py:37) 取房间 bbox，做坐标 swap（`(x,y,z)→(x,z,y)`），再用 [`crop_points`](04_geometry_and_coordinates.md) 把网格点裁到房间内。
- 注册三个额外动作：`look_left` / `look_up` / `look_down`，每次转 **90°**。
- 构造 [`Reconstruct3D`](../../simulator/utils/reconstruct3d.py:9)（用相机分辨率/HFOV/相机相对 agent 偏移做深度反投影）。

### 2.2 六向环视（核心循环）
对每个 **可导航** 网格点 `i`：
```python
new_state = habitat_sim.AgentState(i, [0,0,0,1])   # 朝向归零
self.agents[0].set_state(new_state)

obs = [当前(左0°), step("look_left")左90°, 再左180°, 再左270°]  # 水平 4 向
self.agents[0].set_state(new_state)                # 复位
obs.append(step("look_up"))                        # 上 90°
self.agents[0].set_state(new_state)                # 复位
obs.append(step("look_down"))                      # 下 90°
```
得到 6 张 `[H, W, 5]` 帧（通道 = R,G,B,depth,semantic），对应 6 个朝向四元数
`quats = [(0,0),(90,0),(180,0),(270,0),(0,90),(0,-90)]`。

### 2.3 深度反投影 → 世界点云
```python
for o, q in zip(obs, quats):
    p, valid_mask = self.reconstructor.depth_map2points(o[:,:,3], q, i)  # 深度图→世界坐标
coordinates = concat(p)                       # 所有方向点拼接
obs = stack(obs).reshape(-1, 5)
_points = concat([coordinates, rgb, semantic])      # [N, 6] = xzy + rgb + sem
_points = _points[valid_idx]                        # 滤掉无效深度
_points = 随机抽取 1/10                              # 单点下采样减负
```

### 2.4 全场景聚合 + 体素下采样
```python
points = concat(每个网格点的 _points)
if room_boxes: points = crop_points(points, room_boxes)   # 再次裁到房间
idx = self.reconstructor.downsample_index(points[:, :3])   # 0.5m 体素，每体素≤1000点
return points[idx, :]
```

### 产物
- `data/sampled_data/<scene>/<trail>.npy`：`[M, 6]` 带语义彩色点云。
- `data/sampled_data/<scene>/<trail>.json`：`id → category` 语义标签表（[`get_semantic_labels`](../../simulator/grid_sampler.py:100)）。

---

## 3. 阶段③：实例特征提取（feature_extractor.py）

入口：[`GridSampler.scan_scene()`](../../simulator/feature_extractor.py:52) → [`get_per_instance_feature()`](../../simulator/feature_extractor.py:92)

与阶段②同样做 6 向环视，但**不重建点云**，而是按语义抠图后编码：

```python
for frame in obs:                          # 6 个朝向
    image = frame[..., :3]                 # RGB
    all_semantics = frame[..., 4]          # 语义通道
    for semantic in unique(all_semantics): # 每个出现的实例 id
        if 该实例像素 < 10: continue        # 太小忽略
        mask 出该实例 → 非该实例像素置 255（白底）
        crop 到实例包围框
        cropped_features = encoder.encode(cropped_image)   # ← LlaVa_Encoder
        instance_feature_dict[semantic] = cropped_features.mean(1)  # 序列维取均值
```

不同网格点/朝向看到的同一实例特征会被聚合（`all_instance_feature_dict[instance].append(feature)`）。

### 产物
- `feature_dict`：`{实例语义id: [特征向量, ...]}`，下游 LLaVA 用它把"多感官 token"替换成真实物体表征。

> ⚠️ 依赖未提供的 [`LlaVa_Encoder`](../../simulator/feature_extractor.py:14)（`from model.feature_encoder import LlaVa_Encoder`），
> 仓库中无 `model/feature_encoder.py`，这是 AppleM2 P6 待补的关键缺口。
> 另外 [行 90](../../simulator/feature_extractor.py:90) `return all_instance_feature_dict_final` 返回的是**空 dict**（聚合结果未写回 final），属已知 Bug，见 [`06`](06_issues_and_improvements.md)。

---

## 4. 变体：2D GT 分割导出（semantic_extractor.py）

入口：[`GridSampler.scan_scene()`](../../simulator/semantic_extractor.py:52) → [`get_per_instance()`](../../simulator/semantic_extractor.py:114)

这一版**同时**做两件事：
1. 像阶段②那样反投影点云（[行 83-96](../../simulator/semantic_extractor.py:83)）；
2. 像阶段③那样抠图，但**不编码**，而是把 `image_<n>.jpg`、`depth_<n>.npy`、`<sem>_<n>_cropped.jpg` 落盘到
   `./data/original_2d_gt_seg/<room>/`，作为**2D Ground-Truth 分割数据集**。

实例筛选更严格（[行 134-139](../../simulator/semantic_extractor.py:134)）：
- 只保留 `id ∈ all_ids` 或 `id ≥ 10000`（新物体）；
- 触边实例丢弃（min/max 触到 0 或 719 边界）；
- 像素 < 100 丢弃。

### 产物
- `data/original_2d_gt_seg/<room>/`：原图 + 深度 + 实例抠图（白底）+ 裁剪图。
- `data/sampled_data/<scene>/<bbox_file>.npy`：对应点云。

---

## 5. 物理交互支线（grape_object.py）

不参与上述采集流水线，而是用于**生成交互行为**（抓/放）以构造任务数据：

| 方法 | 作用 |
|------|------|
| [`fetch_object(obj_id)`](../../simulator/grape_object.py:24) | 距离 ≤1m 且在 ±90° 视锥内 → 物体设 KINEMATIC，跟随 agent |
| [`drop_object(drop_dist)`](../../simulator/grape_object.py:62) | 物体恢复 DYNAMIC，向前抛 `drop_dist` 后受重力下落 |
| [`step()` 重载](../../simulator/grape_object.py:70) | 每步同步被抓物体到 agent 前方 0.3m |
| [`step_physics()` 重载](../../simulator/grape_object.py:76) | 推进物理并记录观测（生成抓放视频） |

`check_in_range`（[行 36](../../simulator/grape_object.py:36)）同时校验距离与水平夹角，是"可抓取"的判定核心。

---

## 6. 数据流总表

| 阶段 | 脚本 | 入口方法 | 主产物 | 落盘路径 |
|------|------|----------|--------|----------|
| ① 建网格 | build_grid.py | `build_grids_if_not_exist` | 网格点 | `sampled_data/<scene>/grid_points.npy` |
| ② 采点云 | grid_sampler.py | `scan_scene` | 带语义彩色点云 | `sampled_data/<scene>/<trail>.npy` |
| ③ 提特征 | feature_extractor.py | `scan_scene` | 实例特征字典 | （内存 feature_dict → 下游） |
| 变体 GT | semantic_extractor.py | `scan_scene` | 2D 分割 + 点云 | `original_2d_gt_seg/<room>/`、`<bbox>.npy` |
| 交互 | grape_object.py | `fetch/drop` | 抓放视频/轨迹 | `../color.mp4` 等 |

---

下一篇：[`03_sensors_and_modalities.md`](03_sensors_and_modalities.md) 拆解六大感官的建模方式。
