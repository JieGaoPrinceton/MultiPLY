# MultiPLY 复现指南（HOWTO）

> 本文档基于对项目源码的逐文件分析整理而成，旨在帮助你从零开始理解并复现 **MultiPLY：3D 世界中的多感官以物体为中心的具身大语言模型**。
>
> ⚠️ **重要提示**：原仓库的 README 中 `Requirements` 与 `Dataset Curation` 章节标注为 `TODO`，代码中存在若干硬编码路径、笔误（如 `datasetg`、未定义的 `temperature_token_id`）以及缺失模块（如 `distributed`、`model.feature_encoder`）。因此严格意义上的"一键复现"目前并不现实。本指南会**明确指出这些缺口**，并给出可行的复现/修补路径。

---

## 1. 项目总体架构

MultiPLY 的整体流程可以拆分为三大阶段，对应代码中三个相对独立的模块：

```
┌─────────────────────────────────────────────────────────────────┐
│  阶段 A：多感官仿真与数据采集 (simulator/ + utils/)               │
│  - 基于 Habitat-Sim + HM3D 场景                                    │
│  - 向场景注入 Objaverse / ObjectFolder 物体（带音频、触觉、温度）   │
│  - 网格化扫描场景，提取每个物体实例的视觉/点云/语义特征             │
└─────────────────────────────────────────────────────────────────┘
                              │ 产出特征字典 (.pt) 与 bbox (.json)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  阶段 B：多感官问答数据构建 (data curation, 仓库中标注 TODO)        │
│  - 生成 all_questions.json：包含 question / answer / 各模态引用     │
│  - 设计动作 token 与状态 token 的交互序列                           │
└─────────────────────────────────────────────────────────────────┘
                              │ 产出 all_questions.json
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  阶段 C：模型训练 (model_release/)                                  │
│  - 基于 LLaVA-v1.5-7b，扩展多感官 token 与对应投影器               │
│  - FSDP 分布式训练，双损失：语言建模损失 + 物体选择注意力损失       │
└─────────────────────────────────────────────────────────────────┘
```

### 核心设计思想（与论文对应）

1. **以物体为中心的抽象表示**：场景被编码为一组物体的特征向量（[`dataset.py`](../model_release/dataset.py:70) 中 `_get_scene_feature` 加载 `feature_dict/<scene>/<id>.pt`）。
2. **动作 token**：[`dataset.py`](../model_release/dataset.py:19) 定义了 `<observe>`、`<touch>`、`<hit>`、`<select>`、`<nav>`、`<pick-up>` 等动作 token，表示智能体与环境交互的动作。
3. **状态 token**：交互结果以 `<scene>`、`<visual>`、`<tactile>`、`<sound>`、`<temperature>` 等状态 token 的形式回填到 LLM 输入序列中（[`llava_arch.py`](../model_release/llava/llava/model/llava_arch.py:104) 的 `_insert_feature`）。

---

## 2. 环境准备（Requirements）

仓库未提供完整 `requirements.txt`，以下依赖根据源码 `import` 推断整理。

### 2.1 基础环境

| 组件 | 建议版本 | 说明 |
|------|----------|------|
| Python | 3.8 ~ 3.10 | LLaVA 要求 `>=3.8` |
| CUDA | 11.7+ | FSDP + fp16 训练需要 GPU |
| PyTorch | 2.0.1（配 torchvision 0.15.2） | 见 [`pyproject.toml`](../model_release/llava/pyproject.toml:16) 注释 |

### 2.2 模型训练侧依赖（model_release/）

先安装定制版 LLaVA（包含多感官扩展）：

```bash
cd model_release/llava
pip install -e .
# 训练额外依赖
pip install -e ".[train]"   # deepspeed==0.9.5, ninja, wandb
```

[`pyproject.toml`](../model_release/llava/pyproject.toml:15) 已声明的关键依赖：

```
transformers==4.31.0   tokenizers>=0.12.1   sentencepiece==0.1.99
accelerate==0.21.0     einops==0.6.1        timm==0.6.13
```

训练脚本 [`fsdp_train.py`](../model_release/fsdp_train.py:1) 还额外用到：

```bash
pip install easydict orjson tqdm
```

> ⚠️ **缺口 1**：[`fsdp_train.py`](../model_release/fsdp_train.py:19) `from distributed import init_distributed_device, world_info_from_env` 引用的 `distributed` 模块在仓库中**不存在**。这是 OpenFlamingo / open_flamingo 风格的分布式工具函数，需要你自行补齐（可参考 OpenFlamingo 的 `distributed.py`），实现 `world_info_from_env()`（从环境变量读取 rank/world_size）和 `init_distributed_device(args)`。

### 2.3 仿真与数据采集侧依赖（simulator/）

```bash
# Habitat 仿真核心（建议用 conda）
conda install habitat-sim withbullet -c conda-forge -c aihabitat
pip install habitat-lab          # 提供 ShortestPathFollower 等

# 其它
pip install numpy-quaternion magnum librosa moviepy scipy matplotlib opencv-python pandas
pip install objaverse            # Objaverse 物体下载
pip install msclap               # ObjectFolder 音频 CLAP 特征（embed_features 用）
```

> ⚠️ **缺口 2**：[`feature_extractor.py`](../simulator/feature_extractor.py:14) `from model.feature_encoder import LlaVa_Encoder` 引用的 `model.feature_encoder` 模块在仓库中**缺失**。该编码器负责把裁剪后的物体图像编码成 1024 维特征。复现时需基于 LLaVA 的视觉塔（CLIP ViT-L/14）自行实现一个 `LlaVa_Encoder.encode(image) -> [N, 1024]`。

---

## 3. 数据准备

所有数据默认放在仓库根目录的 `data/` 下，路径由 [`utils/config.py`](../utils/config.py:5) 统一定义：

```
data/
├── hm3d/                              # HM3D 场景（含 *.basis.glb 与语义网格）
│   └── hm3d_annotated_train_basis.scene_dataset_config.json
├── new_hm3d_obj_bbox/                # 原始房间物体 bbox (HM3D_BBOX_DIR)
├── room_bboxes_revised_axis/         # 房间整体 bbox (ROOM_BBOX_DIR)
├── bbox_with_added_objects/          # 注入 Objaverse 物体后的 bbox
├── bbox_with_added_objectfolder/     # 注入 ObjectFolder 物体后的 bbox
├── bbox_with_temperature/            # 带温度标注的 bbox
├── objaverse/
│   ├── selected_objaverse_lvis.txt
│   └── audio_objaverse.txt
├── object_folder/                    # ObjectFolder 元数据 (objects.csv, abo_classes_3d.txt)
├── ObjectFolder/                     # ObjectFolder 实际 3D 模型
├── audio_set/                        # AudioSet (ontology.json, *_segments.csv)
├── sampled_data/                     # 采样输出 (grid_points.npy, *.npy)
└── task_template/                    # 任务模板
```

### 3.1 下载场景与物体资产

1. **HM3D**：从 [Matterport HM3D](https://aihabitat.org/datasets/hm3d/) 申请并下载带语义标注的训练集，解压到 `data/hm3d/`。
2. **Objaverse**：通过 [`Objaverse`](../utils/dataset_interface.py:234) 类按需下载，候选类别由 `selected_objaverse_lvis.txt` / `audio_objaverse.txt` 控制。
3. **ObjectFolder**：下载 ObjectFolder 数据集到 `data/ObjectFolder/`，元数据放 `data/object_folder/`。
4. **AudioSet**：下载 ontology 与片段标注，音频通过 [`AudioSet.get_audio`](../utils/dataset_interface.py:179) 调用 `third_party/fetch_audio.sh` 抓取。

---

## 4. 阶段 A：仿真与特征采集复现步骤

### 步骤 A-1：构建可导航网格点

[`build_grid.py`](../simulator/build_grid.py:1) 为每个 HM3D 场景计算最大可导航岛屿的网格顶点，保存为 `grid_points.npy`：

```bash
cd simulator
python build_grid.py
# 对 data/hm3d/ 下每个场景生成 data/sampled_data/<scene>/grid_points.npy
```

> 注意源码注释："Switch to latest version of habitat before running the code!"——`build_grid` 与后续采样可能需要不同的 habitat-sim 版本。

### 步骤 A-2：场景扫描与点云重建

[`grid_sampler.py`](../simulator/grid_sampler.py:1) 在每个网格点上以 6 个朝向（前/左/后/右/上/下）拍摄 RGB-D-语义图，反投影成带语义的点云：

- 相机参数见 [`sim_conf`](../utils/config.py:33)：分辨率 720×720，相机高度 1.4m，PINHOLE。
- 深度→点云转换见 [`Reconstruct3D.depth_map2points`](../utils/cloud_point_utils.py:17)。
- 体素降采样见 [`Reconstruct3D.downsample_index`](../utils/cloud_point_utils.py:39)（voxel_size=0.5，每体素最多 1000 点）。

```bash
python grid_sampler.py    # 输出 data/sampled_data/<scene>/<trail>.npy
```

### 步骤 A-3：物体实例特征/分割提取

- [`semantic_extractor.py`](../simulator/semantic_extractor.py:1)：导出每个物体实例的 2D 分割图与裁剪图（`data/original_2d_gt_seg/<room>/`）。
- [`feature_extractor.py`](../simulator/feature_extractor.py:1)：对裁剪图用 `LlaVa_Encoder` 编码出 1024 维特征，按实例聚合。

> ⚠️ **缺口 2（重申）**：运行 `feature_extractor.py` 前必须先实现 `model/feature_encoder.py` 中的 `LlaVa_Encoder`。最终目标是在 `data/feature_dict/<scene>/<id>.pt` 下生成训练所需的物体特征。

### 关键坐标约定

代码中反复出现 HM3D 的 `(x, z, y)` 与外部 `(x, y, z)` 坐标互换（如 [`grid_sampler.py`](../simulator/grid_sampler.py:26) 与 [`multisensory_simulator.py`](../simulator/multisensory_simulator.py:51)），复现自定义数据时务必保持一致，否则物体会错位。

---

## 5. 阶段 B：问答数据构建（Dataset Curation）

README 中此节为 `TODO`，但可从 [`dataset.py`](../model_release/dataset.py:1) 的读取逻辑**逆推**出 `all_questions.json` 的结构。每个样本是一个字典，字段如下：

| 字段 | 类型 | 含义 | 对应读取代码 |
|------|------|------|--------------|
| `question` | str | 问题文本，内嵌状态 token | [`__getitem__`](../model_release/dataset.py:168) |
| `answer` | str | 答案文本 | 同上 |
| `scene` | str | 场景/房间 id，定位 `feature_dict/<scene>/` | [`_get_scene_feature`](../model_release/dataset.py:70) |
| `visual` | int | 视觉观察物体 id | [`_get_visual_feature`](../model_release/dataset.py:94) |
| `tactile_reading` | str | 触觉读数目录名 | [`_get_tactile_feature`](../model_release/dataset.py:105) |
| `impact_sound` / `scene_id` | int/str | 敲击音 / 环境音 | [`_get_sound_feature`](../model_release/dataset.py:120) |
| `temperature` | - | 温度读数 | [`_get_temperature_feature`](../model_release/dataset.py:112) |
| `prediction` | list[int] | 每个场景物体的监督标签（用于物体选择损失） | [`__getitem__`](../model_release/dataset.py:187) |

### 文本格式约定

[`__getitem__`](../model_release/dataset.py:168) 中文本统一构造为：

```
Question: {question} Answer: {answer} </s>
```

其中状态 token（如 `<scene>`、`<tactile>`、`<sound>`、`<visual>`）会按对应特征的长度被**重复填充**，使 token 数量与特征数量一一对应，再由模型在 [`_insert_feature`](../model_release/llava/llava/model/llava_arch.py:104) 处用真实特征替换 embedding。

### prediction 标签语义

在训练损失中（[`fsdp_train.py`](../model_release/fsdp_train.py:115)）：
- `1` → 该物体是答案相关物体（正样本，权重 1）
- `0` → 无关物体（负样本，权重 0.2）
- `-1` → 忽略（权重 0）

> ⚠️ **缺口 3**：[`dataset.py`](../model_release/dataset.py:179) 使用了 `self.temperature_token_id`，但该属性在 `__init__` 中**从未定义**；[`_get_temperature_feature`](../model_release/dataset.py:112) 也未在 `try` 失败时返回有效值。复现时需补全温度 token 的注册（在 [`builder.py`](../model_release/llava/llava/model/builder.py:136) 的 `additional_special_tokens` 中加入 `TEMP_TOKEN` 并为其建投影器）。

---

## 6. 阶段 C：模型训练复现步骤

### 6.1 模型扩展点

[`load_pretrained_model`](../model_release/llava/llava/model/builder.py:26) 在加载 `liuhaotian/llava-v1.5-7b` 后，通过 `add_multisensory_token=True` 注册 7 个多感官 token（[`builder.py`](../model_release/llava/llava/model/builder.py:136)），并 `resize_token_embeddings`。

[`LlavaMetaModel`](../model_release/llava/llava/model/llava_arch.py:28) 为每种模态建立独立投影器，把 1024 维特征映射到 LLM 隐藏维度：

- `mm_projector`：场景 / 视觉特征
- `tactile_projector`、`sound_projector`、`visual_projector`：对应模态

### 6.2 训练入口与超参

主流程见 [`main`](../model_release/fsdp_train.py:175)：

| 配置 | 值 | 位置 |
|------|----|------|
| 基座模型 | `liuhaotian/llava-v1.5-7b` | [行 229](../model_release/fsdp_train.py:229) |
| 数据集路径 | `../../all_questions.json` | [行 234](../model_release/fsdp_train.py:234) |
| batch_size | 2 | [行 237](../model_release/fsdp_train.py:237) |
| 优化器 | AdamW, lr=1e-6 | [行 261](../model_release/fsdp_train.py:261) |
| FSDP 策略 | SHARD_GRAD_OP, fp16 混合精度 | [行 249](../model_release/fsdp_train.py:249) |
| 包装单元 | `LlamaDecoderLayer` | [行 221](../model_release/fsdp_train.py:221) |

> 注意：训练时显式 `del model.model.vision_tower`（[行 243](../model_release/fsdp_train.py:243)），因为特征已离线提取，无需在线视觉塔。

### 6.3 双损失设计

[`train_one_epoch`](../model_release/fsdp_train.py:80) 同时优化两个损失：

1. **loss1（语言建模损失）**：标准的 next-token 预测，仅对答案部分计算（通过 token id `22550` 即 "Answer" 定位答案起点，之前的 label 置 -100，见 [行 97-100](../model_release/fsdp_train.py:97)）。
2. **loss2（物体选择注意力损失）**：用最后一层隐状态与场景特征做点积得到注意力，对 `prediction` 标签做带权 `binary_cross_entropy_with_logits`（[行 111-129](../model_release/fsdp_train.py:111)），`pos_weight=5`。

```
总损失 = loss1 + loss2
```

### 6.4 启动训练

按 README 的集群示例（已翻译于 [`README_zh.md`](README_zh.md)）使用 `torchrun` 启动。单机多卡的最小示例：

```bash
cd model_release
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=true

torchrun --nnodes=1 --nproc_per_node=8 \
    fsdp_train.py --folder retrieval_attention3 --num_epochs=1000
```

> ⚠️ 启动前请确认：
> 1. 已实现 `distributed.py`（缺口 1）。
> 2. `../../all_questions.json` 路径正确（相对 `model_release/`，即仓库上两级；建议改成项目内可控路径）。
> 3. `data/feature_dict/`、`data/bboxes/` 等特征目录已由阶段 A 生成。

检查点保存在 `--folder` 指定目录，命名为 `checkpoint_<epoch>.pt`（[`save_checkpoint`](../model_release/fsdp_train.py:65)）。

### 6.5 评估

[`eval`](../model_release/fsdp_train.py:138) 提供生成式精度评估：截取 "Answer:" 之前作为输入，`generate` 最多 10 个新 token，与 ground truth 逐字符比较计算 accuracy。注意主流程当前**未调用** `eval`，需自行接入。

---

## 7. 已知缺口与复现 Checklist

为方便复现，下面汇总所有需要补齐的点：

- [ ] **补齐 `distributed.py`**：实现 `world_info_from_env()` 与 `init_distributed_device(args)`（参考 OpenFlamingo）。
- [ ] **实现 `model/feature_encoder.py` 的 `LlaVa_Encoder`**：用 CLIP ViT-L/14 输出 1024 维特征。
- [ ] **修复温度模态**：在 [`builder.py`](../model_release/llava/llava/model/builder.py:136) 注册 `TEMP_TOKEN`，在 [`dataset.py`](../model_release/dataset.py:1) 定义 `temperature_token_id` 与对应投影器，并修正 [`_get_temperature_feature`](../model_release/dataset.py:112) 返回逻辑。
- [ ] **修正笔误路径**：[`_get_visual_feature`](../model_release/dataset.py:98) 中的 `./datasetg/feature_dict` 应为 `./dataset/feature_dict`。
- [ ] **统一数据根目录**：`fsdp_train.py` 与 `dataset.py` 中混用了 `../../`、`./dataset/`、`./datasetg/` 等相对路径，建议统一改为基于 [`config.py`](../utils/config.py:5) 的绝对路径。
- [ ] **构建 `all_questions.json`**：按第 5 节的字段约定生成问答数据（README 的 Dataset Curation 仍为 TODO）。
- [ ] **生成离线特征**：完成阶段 A，产出 `data/feature_dict/`、`data/bboxes/`、各模态读数目录。
- [ ] **去除 `__getitem__` 的裸 `except`**：[`dataset.py`](../model_release/dataset.py:212) 出错时静默回退到 `idx-1`，会掩盖数据问题，调试期建议打开打印。

---

## 8. 推荐的复现顺序

```
1. 环境搭建（第 2 节）→ 先把 model_release/llava 装好，能加载 LLaVA-7b
2. 用随机特征跑通训练骨架：
   - dataset.py 在缺字段时会返回 torch.randn 占位（见 _get_*_feature）
   - 先补好 distributed.py，构造一个最小 all_questions.json（哪怕只有几条）
   - 确认 forward / 双损失 / FSDP 能跑起来
3. 实现 LlaVa_Encoder → 跑通阶段 A 仿真采集，产出真实 feature_dict
4. 构建真实 all_questions.json（阶段 B）
5. 全量训练 + 接入 eval 评估
```

> 建议：第 2 步用"假数据 + 小模型"先打通端到端管线，再逐步替换为真实多感官数据，可大幅降低调试成本。

---

## 9. 参考

- 论文：[MultiPLY (arXiv:2401.08577)](https://arxiv.org/abs/2401.08577)
- 项目主页：<https://vis-www.cs.umass.edu/multiply/>
- 基座模型：[LLaVA](https://github.com/haotian-liu/LLaVA)
- 仿真器：[Habitat-Sim](https://github.com/facebookresearch/habitat-sim) / [Sound-Spaces](https://github.com/facebookresearch/sound-spaces)
- 物体资产：[Objaverse](https://objaverse.allenai.org/) / [ObjectFolder](https://objectfolder.stanford.edu/) / [HM3D](https://aihabitat.org/datasets/hm3d/)
