# 06 · 已知问题、缺陷与改进建议

> 基于对全部源码的审读，汇总**确凿的 Bug、设计缺陷、平台移植障碍**，并给出可执行的改进方向。
> 这些直接关系到 AppleM2 P6（云端数据采集）能否顺利落地，见 [`../../AppleM2/Plan.md`](../../AppleM2/Plan.md)。

---

## 1. 确凿 Bug（会导致错误结果或崩溃）

### B1. feature_extractor 返回空特征字典
[`feature_extractor.py:90`](../../simulator/feature_extractor.py:90)：
```python
all_instance_feature_dict = defaultdict(list)
all_instance_feature_dict_final = dict()      # 始终为空
...
for instance, feature in instance_feature_dict.items():
    all_instance_feature_dict[instance].append(feature)   # 累积进 all_...，没动 ...final
return all_instance_feature_dict_final         # ← 返回空 dict！
```
**后果**：阶段③产出的 `feature_dict` 永远是空的，特征实际丢失。
**修复**：循环后做聚合写回，例如
```python
for k, v in all_instance_feature_dict.items():
    all_instance_feature_dict_final[k] = np.mean(np.stack(v), axis=0)  # 或保留 list
return all_instance_feature_dict_final
```

### B2. 缺失 LlaVa_Encoder 模块
[`feature_extractor.py:14`](../../simulator/feature_extractor.py:14) `from model.feature_encoder import LlaVa_Encoder`
—— 仓库中**不存在** `model/feature_encoder.py`，直接 import 即报错。
**后果**：阶段③无法运行。
**修复**：补齐 `LlaVa_Encoder`（封装 LLaVA 视觉塔 `encode(image)→特征`），这正是 AppleM2 P6 待办。

### B3. Reconstruct3D.crop_points 未完成
[`reconstruct3d.py:73`](../../simulator/utils/reconstruct3d.py:73)：
```python
def crop_points(self, points, bbox):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    obj_points = open3d.geometry.crop_point_cloud(pcd, bbox[0], bbox[1])  # open3d 未导入(应为 o3d)，API 也不存在
    # 无 return
```
**后果**：调用即 `NameError`/`AttributeError`。所幸实际裁剪走的是 `utils.cloud_point_utils.crop_points`，此函数是死代码。
**修复**：删除该死方法，或用 `o3d.geometry.AxisAlignedBoundingBox` + `crop` 正确实现。

### B4. semantic_extractor 把深度当 uint8 保存
[`semantic_extractor.py:119`](../../simulator/semantic_extractor.py:119)：
```python
depth = frame[..., 3].astype(np.uint8)   # 深度是米制浮点，转 uint8 会截断/溢出
np.save("depth_%d.npy", depth)
```
**后果**：保存的"GT 深度"被破坏（>255m 溢出、小数丢失）。
**修复**：保存原始 `float32` 深度（`frame[...,3].astype(np.float32)`）。

### B5. 硬编码分辨率 719
[`semantic_extractor.py:138`](../../simulator/semantic_extractor.py:138) 用 `== 719` 判断触边，写死了 720 分辨率。
**后果**：改分辨率即失效。
**修复**：用 `self.h-1 / self.w-1` 动态判断。

---

## 2. 设计缺陷（能跑但不健壮/难维护）

### D1. 三份同名 GridSampler 复制粘贴
`grid_sampler.py` / `feature_extractor.py` / `semantic_extractor.py` 各有一个 `GridSampler`，
扫描骨架（6 向环视 + `degree2quat` + `parse_visual_observation` + `get_semantic_labels`）几乎逐行重复。
**改进**：抽出公共基类 `BaseGridScanner`，三种产物用钩子方法（`on_frame` / `on_instance`）区分。

### D2. import 路径不一致（包 vs 相对）
- `grid_sampler.py` / `grape_object.py`：`from simulator.multisensory_simulator import ...`（包 import）。
- `feature_extractor.py` / `semantic_extractor.py`：`from multisensory_simulator import ...`（同目录相对）。

**后果**：从不同工作目录运行会有的能跑有的报 `ModuleNotFoundError`。
**改进**：统一为包内绝对 import（`from simulator.xxx import ...`）并加 `__init__.py` 导出。

### D3. 裸 except 吞异常
[`feature_extractor.py:185`](../../simulator/feature_extractor.py:185)、[`semantic_extractor.py:227`](../../simulator/semantic_extractor.py:227)、
[`dataset_interface.py:461`](../../simulator/utils/dataset_interface.py:461) 等多处 `try: ... except: continue`。
**后果**：物体下载/编码失败被静默跳过，难以定位"为什么某些物体没进数据集"。
**改进**：`except Exception as e: log.warning(...)`，至少打印失败原因与对象 id。

### D4. quaternion import 的"魔法注释"
多处 `import quaternion # Remove this will cause invalid pointer error !!!!`。
这是 numpy-quaternion 与 habitat_sim native 库的初始化顺序耦合。
**改进**：在包 `__init__.py` 统一最先 import，并写明根因（避免后人误删）。

### D5. 大量 TODO / 注释掉的功能
- `update_navmesh()` 被注释（注入 STATIC 物体后导航网格没更新，可能"穿模"导航）。
- 音频材质不支持（sound-spaces 限制）。
- `sample_rirs`、`calculate_audio` 中的混响跨步处理标 TODO。
**改进**：在云端环境逐项验证并补全，尤其 `update_navmesh` 关系到注入物体后的可达性。

---

## 3. 性能问题

### P1. downsample_index 三重 Python 循环
[`reconstruct3d.py:53-62`](../../simulator/utils/reconstruct3d.py:53)：用 `np.zeros(..., dtype=object)` 建体素网格 + 嵌套 for 初始化 + 逐点 append。
**后果**：大场景点数百万时极慢、内存高。
**改进**：用 `np.floor((p-min)/voxel)` 算体素索引后 `np.unique(..., return_inverse=True)` 向量化分桶，或直接用
`open3d.voxel_down_sample` / `scipy.spatial.cKDTree`。

### P2. 每帧重复编码整图
[`feature_extractor.py:96-97`](../../simulator/feature_extractor.py:96) 对每帧先 `encoder.encode(整图)`（结果未被使用），
再对每个实例抠图各编码一次。整图那次是浪费。
**改进**：删去无用的整图编码，或缓存复用。

---

## 4. 平台移植障碍（Apple M2 视角）

| 障碍 | 说明 | 对策 |
|------|------|------|
| habitat-sim 编译 | M2(ARM) 上官方轮子/编译困难，音频后端(RLR-Audio-Propagation)更难 | 采集链路整体放**云端 Linux**（AppleM2 P6） |
| sound-spaces 音频 | 依赖特定 habitat 音频分支，M2 基本无法用 | 音频采集仅云端 |
| open3d / objaverse 下载 | 大资产下载 + open3d 在 M2 兼容性 | 资产准备在云端完成，本地只消费产物 |
| CUDA 相关编码 | LLaVA 编码器默认 CUDA | `LlaVa_Encoder` 需支持 `get_device()`（参考 AppleM2 device 抽象） |

**结论**：模拟器**不适合**在 M2 本地跑，应作为云端服务；M2 仅消费 `feature_dict`/点云做下游 debug，与 [`../../AppleM2/Plan.md`](../../AppleM2/Plan.md) 的本地/云端切分一致。

---

## 5. 改进优先级建议

| 优先级 | 项 | 理由 |
|--------|----|----|
| 🔴 P0 | B1 空特征字典、B2 补 LlaVa_Encoder | 不修则阶段③完全无产出 |
| 🔴 P0 | B4 深度 uint8 截断 | 破坏 GT 数据，影响下游正确性 |
| 🟠 P1 | D2 import 统一、D1 抽公共基类 | 决定可维护性与可复现性 |
| 🟠 P1 | P1 体素下采样向量化 | 大规模采集的吞吐瓶颈 |
| 🟡 P2 | D3 异常日志、D5 update_navmesh | 提升健壮性与数据完整性 |
| 🟢 P3 | B3 删死代码、B5 动态分辨率、P2 去冗余编码 | 清理与小优化 |

---

## 6. 一页纸总结

模拟器整体设计**思路清晰**（Habitat 基座 + 6 向环视 + 多资产注入 + 多感官 token），
但工程上处于"研究原型"状态：存在**会致空产出的 Bug（B1/B2）**、**坐标/精度陷阱（B4、坐标 swap）**、
**复制粘贴与 import 不一致（D1/D2）**，以及**M2 无法本地运行的平台约束**。
云端落地 P6 前，应优先修复 🔴 项并补齐 `LlaVa_Encoder`。
