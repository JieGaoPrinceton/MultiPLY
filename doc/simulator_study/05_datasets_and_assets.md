# 05 · 数据集与资产体系

> 模拟器要"有场景、有物体、有声音、有材质"才能产数据。本文梳理四大资产来源、目录约定与接口。

---

## 1. 资产总览

| 资产 | 角色 | 接口类 | 目录常量 |
|------|------|--------|----------|
| HM3D | 室内场景（房间几何 + 原生语义） | [`HM3D`](../../simulator/utils/dataset_interface.py:16) | `HM3D_DIR` / `HM3D_BBOX_DIR` / `ROOM_BBOX_DIR` |
| Objaverse | 可注入 3D 物体（外观+发声+可触） | [`Objaverse`](../../simulator/utils/dataset_interface.py:229) | `OBJAVERSE_DIR` |
| ObjectFolder | 敲击声/材质（触觉来源） | [`ObjectFolder`](../../simulator/utils/dataset_interface.py:312) | `OBJECTFOLDER_DIR` / `OBJECTFOLDER_OBJECTS_DIR` |
| AudioSet | 环境声源音频 | [`AudioSet`](../../simulator/utils/dataset_interface.py:102) | `AUDIOSET_DIR` |

全部目录在 [`config.py`](../../simulator/utils/config.py:5) 以 `DATA_DIR=simulator/data` 为根集中定义。

---

## 2. 目录结构约定（data/）

```
simulator/data/
├── hm3d/                          # HM3D 场景：<scene>/<id>.basis.glb, .semantic.txt
│   └── hm3d_annotated_train_basis.scene_dataset_config.json
├── hm3d_obj_bbox/                 # HM3D_BBOX_DIR：每房间原生物体 bbox json
├── room_bboxes/                   # ROOM_BBOX_DIR：每场景房间整体 bbox
├── bbox_with_added_objects/       # 注入 Objaverse 物体后的 bbox
├── bbox_with_added_objectfolder/  # 注入 ObjectFolder 物体后的 bbox
├── bbox_with_temperature/         # 带温度标注的 bbox
├── objaverse/                     # Objaverse：selected_objaverse_lvis.txt 等类别清单
├── object_folder/                 # ObjectFolder：objects.csv, abo_classes_3d.txt
├── ObjectFolder/                  # ObjectFolder 实际模型 <id>/model_new.obj + features/
├── audio_set/                     # AudioSet：ontology.json + *_segments.csv
├── task_template/                 # 任务模板
└── sampled_data/                  # 采集产物：<scene>/grid_points.npy, <trail>.npy
```

---

## 3. HM3D（场景）

[`HM3D`](../../simulator/utils/dataset_interface.py:16) 负责房间/场景的 bbox 与文字描述：

- [`load_room`](../../simulator/utils/dataset_interface.py:37)：读单房间 bbox（`(x,y,z)` 约定）。
- [`load_scene`](../../simulator/utils/dataset_interface.py:52)：聚合一个场景的所有房间。
- [`scene_description`](../../simulator/utils/dataset_interface.py:60)：把房间生成给 LLM 的文字描述，三种格式：
  - `topbottom`：房间整体 bbox + 每物体 `<class>(id): bbox`；
  - `center`：每物体类名 + 中心点；
  - `object_name`：仅类名+id。
- [`multi_modal_scene_description`](../../simulator/utils/dataset_interface.py:79)：在描述里给物体追加感官标签
  （`objaverse → (audio, tactile)`、`objectfolder → (tapsound)`）。

> 场景 id 形如 `00009-vLpv2VX547B`，`.glb` 文件名取 `id.split("-")[1]`（[`config.py:33`](../../simulator/utils/config.py:33)）。

---

## 4. Objaverse（可注入物体）

[`Objaverse`](../../simulator/utils/dataset_interface.py:229)：基于 LVIS 标注的类别 → uid 映射，在线下载 3D 模型。

```python
self.lvis = {类别: [uid,...]}   # 仅保留 selected_objaverse_lvis.txt / audio_objaverse.txt 中的类别
Objaverse.get_objects(uids)     # objaverse.load_objects 下载并返回 uid→本地路径
```

采集时用法（[`feature_extractor.py:180`](../../simulator/feature_extractor.py:180)）：
```python
id2  = random.choice(objaverse.lvis[class_name])  # 该类随机选一个实例
path = objaverse.get_objects([id2])[id2]          # 下载得到 .glb 路径
new_obj = {"path": path, "bbox": bbox["bbox"], "id": bbox["id"]}
```
类名会先剥离 `(soft)/(hard)/(deformable)/(hot)/(cold)` 等感官/物性后缀再查表。

---

## 5. ObjectFolder（触觉/材质/敲击声）

[`ObjectFolder`](../../simulator/utils/dataset_interface.py:312)：核心是"类别+材质"双索引。

- 解析 `objects.csv`（id→category, id→material）与 `abo_classes_3d.txt`（类别重映射）。
- `cate2materialset`：只保留**同一类别下存在 ≥2 种材质**的类（[行 335](../../simulator/utils/dataset_interface.py:335)），
  因为只有"同物不同材质"才能构造有区分度的触觉/材质问答（ambiguous 样本）。
- [`get_objects("cup(Glass)")`](../../simulator/utils/dataset_interface.py:361)：正则提取材质 → 在该类中筛出指定材质实例 → 返回模型路径。

特征与问答构造：
- [`embed_features`](../../simulator/utils/dataset_interface.py:438)：用 **CLAP** 把敲击声 `results/*` 编码为 `features/<i>.pt`。
- [`prepare_adapter_data`](../../simulator/utils/dataset_interface.py:464)：生成
  `{"impact_sound": ..., "question": "What's the material of the object? <Tap>", "answer": 材质}`，
  即把触觉感官落到 `<Tap>` token + CLAP 特征上。
- 几何工具：[`modify_obj`](../../simulator/utils/dataset_interface.py:380)（换轴）、`normalize_pts`、`load_obj`、`generate_vertices_and_forces`（造顶点+受力，供敲击模拟）。

---

## 6. AudioSet（环境声源）

[`AudioSet`](../../simulator/utils/dataset_interface.py:102)：从 Google AudioSet 本体树中筛选**家居/乐器/电器**类声音，作为可放进房间的声源。

- 本体是**图不是树**（`query_handles = ["Music", "Sounds of things"]` 为可见根）。
- `valid_cate` 白名单（乐器/家居声/电话铃/门铃...）、`block_cate` 黑名单（人声/车辆）。
- [`iterative_query`](../../simulator/utils/dataset_interface.py:191)：沿 `node→child` 图做可达集合展开，收集类下所有音频 id。
- [`get_audio(id)`](../../simulator/utils/dataset_interface.py:174)：若本地无则用 `fetch_audio.sh`（youtube-dl）按起止秒下载片段，`librosa` 读成 16kHz 波形。

下游：这些波形作为 [`calculate_audio`](../../simulator/multisensory_simulator.py:165) 的"干声"，与 RIR 卷积成空间音频（见 [`03`](03_sensors_and_modalities.md)）。

---

## 7. 物体物性扩展（材质二态）

两个轻量类用于"同物多材质"样本采样：
- [`Objaverse_Material`](../../simulator/utils/dataset_interface.py:263)：从 `objaverse_random_obj_material_dict.json` 按类抽样，
  并保证至少抽到一个 **ambiguous**（同类 ≥2 材质）组合（[`get_random_objs`](../../simulator/utils/dataset_interface.py:281)）。
- [`Objaverse_Material2`](../../simulator/utils/dataset_interface.py:301)：从扁平列表连续切片。

---

## 8. 资产 → 感官 映射速查

```
HM3D          → 场景几何 + 原生语义（视觉/深度/语义底座）
Objaverse     → 注入物体外观（视觉）+ (audio, tactile) 标签
ObjectFolder  → 敲击声/材质（触觉，<Tap> + CLAP 特征）
AudioSet      → 声源干声（听觉，与 RIR 卷积）
bbox 后缀     → 温度(_hot/_cold)、软硬(_soft/_hard)、可变形(deformable)
```

---

下一篇：[`06_issues_and_improvements.md`](06_issues_and_improvements.md) 汇总 Bug、缺陷与改进建议。
