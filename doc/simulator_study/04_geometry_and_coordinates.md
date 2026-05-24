# 04 · 坐标系、几何与点云重建

> 这是模拟器中最容易出错、也最值得讲透的部分：**坐标系约定、四元数构造、深度反投影、点云体素下采样**。

---

## 1. 两套坐标约定（坑的根源）

| 来源 | 约定 | 出现位置 |
|------|------|----------|
| HM3D / Habitat 世界 | `(x, z, y)`（y 为高度轴，第 2 维是垂直方向） | grid_points、agent location |
| 外部 bbox / 物体标注 | `(x, y, z)`（z 为高度轴，第 3 维是垂直方向） | room_bboxes、obj bbox json |

代码注释多处明示：
- [`multisensory_simulator.py:51`](../../simulator/multisensory_simulator.py:51) `# v in (x, y, z) format but hm3d in (x, z, y) format`
- [`dataset_interface.py:38`](../../simulator/utils/dataset_interface.py:38) `# Coordinates in (x,y,z) format`

因此凡是"外部 bbox 进 Habitat 世界"都要手动 swap 第 2、3 维。典型例子：

[`grid_sampler.py:26-27`](../../simulator/grid_sampler.py:26)：
```python
_min = [_min[0], _min[2], _min[1]]   # (x,y,z) → (x,z,y)
_max = [_max[0], _max[2], _max[1]]
```

[`feature_extractor.py:56`](../../simulator/feature_extractor.py:56)：
```python
room_bbox = [[room_bbox[0][0], room_bbox[0][2], room_bbox[0][1]],
             [room_bbox[1][0], room_bbox[1][2], room_bbox[1][1]]]
```

物体定位（[`_place_objs`](../../simulator/multisensory_simulator.py:71)）也遵循此规则：
```python
_loc = [(v[0][0]+v[1][0])/2, v[0][2], (v[0][1]+v[1][1])/2]  # 取 bbox 中心，高度用 z(=v[..][2])
```

> **结论**：在这套代码里看到 `[a[0], a[2], a[1]]` 这种"交换后两维"的写法，几乎都是坐标系转换，不是笔误。

---

## 2. 物体注入的缩放与摆放（_place_objs）

[`_place_objs()`](../../simulator/multisensory_simulator.py:47) 把外部 3D 模型按目标 bbox 自动适配：

```python
# 1. 先建临时物体，量它自身的包围盒
object_template = obj_attr_mgr.create_new_template(path)
obj = rigid_obj_mgr.add_object_by_template_id(...)
_bbox = obj.root_scene_node.compute_cumulative_bb()

# 2. 用"目标高度 / 自身高度"算等比缩放
_scale = (v[1][2] - v[0][2]) / (_bbox.top - _bbox.bottom)   # 目标 z 跨度 / 模型竖直跨度

# 3. 删临时物体，按缩放+语义id重建
object_template.scale = np.ones(3) * _scale
object_template.semantic_id = i["semantic_id"]
obj = rigid_obj_mgr.add_object_by_template_id(...)

# 4. 平移到 bbox 中心（注意 -_bbox.center() 修正模型自身原点偏移）
obj.translation = -_bbox.center() + _loc

# 5. 可选旋转/物理
if "rot":  obj.rotation = mn.Quaternion.rotation(mn.Deg(rot), [0,1,0])  # 绕 y 轴
if "mass": DYNAMIC + 设质量；else STATIC
```

要点：
- **等比缩放**仅依据高度（z 跨度），假设模型与目标 bbox 比例一致；
- `-_bbox.center()` 是关键修正：先把模型几何中心拉回原点，再平移到目标位置；
- 绕 **y 轴**（`[0,1,0]`）旋转，符合"水平转向"直觉。

---

## 3. 四元数构造（degree2quat）

环视用的朝向四元数由 [`degree2quat`](../../simulator/grid_sampler.py:115) 生成：

```python
@staticmethod
def degree2quat(z=0, x=0):
    assert (z * x) == 0                 # 不允许同时绕两轴
    if z:                               # 绕 z（水平转向，look_left）
        half = deg2rad(z) / 2
        return [0, sin(half), 0, cos(half)]    # [x,y,z,w] 形式，绕 y 轴分量
    elif x:                             # 绕 x（俯仰，look_up/down）
        half = deg2rad(x) / 2
        return [sin(half), 0, 0, cos(half)]
    else:
        return [0, 0, 0, 1]             # 单位四元数（无旋转）
```

六向调用：`[(0,0),(90,0),(180,0),(270,0),(0,90),(0,-90)]`
→ 水平 0/90/180/270°（左转一圈）+ 抬头 90° + 低头 90°，恰好把上半 + 水平一圈采全。

> 注意四元数分量顺序是 `[x, y, z, w]`（scipy `Rotation.from_quat` 约定），与 Habitat 内部 `[w,x,y,z]` 不同，使用时需对应。

---

## 4. 深度反投影：depth_map2points

核心数学在 [`Reconstruct3D.depth_map2points`](../../simulator/utils/reconstruct3d.py:18)。

### 4.1 焦距
```python
self.focal_length = (w / 2) / tan(deg2rad(hfov / 2))     # 由水平视场角反推像素焦距
```

### 4.2 像素 → 相机坐标
```python
_x, _z = meshgrid(arange(w), arange(h-1, -1, -1))         # 注意 z 方向翻转（图像 y 向下）
x = (_x - (w-1)/2) * depth / focal_length                 # 横向
y = depth                                                 # 前向（深度即沿光轴距离）
z = (_z - (h-1)/2) * depth / focal_length                 # 纵向
_points = stack([x, z, y])                                # 排成 (x, z, y) ← 对齐 HM3D 约定
```

### 4.3 相机 → agent → 世界
```python
_points = rot.inv().apply(_points)        # 用该朝向四元数把相机系点转回 agent 系
_points[:,0] += loc[0]                     # 平移到世界（agent 位置）
_points[:,1] += loc[1]
_points[:,2] -= loc[2]                     # ← 第三维取反（reverse axis）
return _points + self.camera2agent         # 再加相机相对 agent 的偏移 [0,1.4,0]
```

### 4.4 有效掩码
```python
valid_mask = (depth > 0) & (depth < 100)   # 滤掉 0（无返回）与过远（>100m）
```

> **几何直觉**：针孔模型下，像素 `(u,v)` 对应的 3D 点 = `深度 × 归一化方向`；
> 这里把方向拆成横/纵两个分量，深度直接当前向距离 y，再经旋转+平移搬到世界系。
> 第三维 `-= loc[2]` 与 `stack([x,z,y])` 的轴序配合，是为了吻合 HM3D 的 `(x,z,y)` 世界约定。

---

## 5. 点云下采样：downsample_index（体素化）

[`downsample_index`](../../simulator/utils/reconstruct3d.py:40)：基于 **0.5m 体素**的均匀稀释。

```python
voxel_size = 0.5
num_points_per_voxel = 1000

dist = norm(points); 丢弃 dist >= 100 的远点
按 (max-min)/voxel_size 划分 X/Y/Z 体素网格
每点按坐标落桶 voxel_grid[i][j][k].append(point_idx)
每个体素内：
    若点数 > 1000 → 随机抽 1000
    否则全留
```

作用：让点云在空间上**密度均衡**（避免近处过密、远处稀疏），同时控制总点数。
代价：三重 for 循环初始化体素 + 遍历分桶，**大场景较慢**（改进点见 [`06`](06_issues_and_improvements.md)）。

---

## 6. 点云裁剪：crop_points / Reconstruct3D.crop_points

- `grid_sampler` / `semantic_extractor` 调用的是 [`utils.cloud_point_utils.crop_points`](../../simulator/grid_sampler.py:13)（项目根 `utils/`，按 bbox 列表裁剪）。
- [`Reconstruct3D.crop_points`](../../simulator/utils/reconstruct3d.py:73) 用 open3d 裁剪，但实现**未完成**（`open3d.geometry.crop_point_cloud` 拼写为 `open3d` 未导入、且无 return），是死代码/Bug，见 [`06`](06_issues_and_improvements.md)。

---

## 7. 顶视图坐标转换（调试可视化）

[`_convert_points_to_topdown`](../../simulator/multisensory_simulator.py:118)：把 3D 世界点投到 2D 俯视图像素：
```python
px = (point[0] - bounds[0][0]) / meters_per_pixel    # x → 列
py = (point[2] - bounds[0][2]) / meters_per_pixel    # z(深度) → 行
```
仅用于 [`show_top_down_map`](../../simulator/multisensory_simulator.py:101) 绘制 agent 位置与路径，便于人工核对导航是否合理。

---

## 8. 几何处理速查

| 操作 | 函数 | 关键参数 |
|------|------|----------|
| 像素→世界点 | `depth_map2points` | focal=w/2/tan(hfov/2)，深度阈 (0,100) |
| 朝向四元数 | `degree2quat` | 绕 y(水平) 或 x(俯仰)，[x,y,z,w] |
| 体素下采样 | `downsample_index` | voxel=0.5m，≤1000 点/体素 |
| bbox 坐标换轴 | 手动 `[a0,a2,a1]` | (x,y,z) ↔ (x,z,y) |
| 物体缩放 | `_place_objs` | scale = 目标高 / 模型高 |

---

下一篇：[`05_datasets_and_assets.md`](05_datasets_and_assets.md) 梳理资产与数据集体系。
