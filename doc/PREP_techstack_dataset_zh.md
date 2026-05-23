# MultiPLY 复现准备计划：技术栈与数据集

> 本文档是 [`HOWTO_reproduce_zh.md`](HOWTO_reproduce_zh.md) 的**前置准备篇**，专注于复现开始前必须搞定的两件事：
> 1. **技术栈环境**（两套相互冲突的依赖：仿真侧 vs 训练侧）
> 2. **数据集获取与组织**（HM3D / Objaverse / ObjectFolder / AudioSet）
>
> 目标：执行完本计划后，你应当拥有一套可加载 LLaVA-7b 的训练环境、一套可运行 Habitat-Sim 的仿真环境，以及按 [`config.py`](../utils/config.py:5) 约定就位的 `data/` 目录。

---

## 0. 关键结论先行

| 事项 | 结论 |
|------|------|
| 环境是否能合一 | **不能**。仿真侧（habitat-sim）与训练侧（transformers==4.31 + FSDP）依赖冲突，必须用**两个独立 conda 环境**。 |
| 最低 GPU 要求 | 训练 LLaVA-7b + FSDP fp16，建议 **≥4×A100 40G** 或 8×3090（24G 勉强，需开 offload）。 |
| 仿真是否需要 GPU | habitat-sim 渲染需要带显示/EGL 的 GPU，CPU 也可跑但极慢。 |
| 磁盘预估 | HM3D(~130G) + Objaverse(按需,数百 G) + ObjectFolder(~数百 G) + AudioSet(按需) + 采样特征。预留 **≥1.5TB**。 |
| 数据是否现成 | **否**。`all_questions.json`、`feature_dict/` 均需自行生成（README 的 Dataset Curation 为 TODO）。 |

---

## 1. 技术栈准备

### 1.1 总体方案：双环境隔离

```
conda env: multiply-train   →  跑 model_release/  (训练 + 模型加载)
conda env: multiply-sim     →  跑 simulator/      (Habitat 仿真 + 数据采集)
两个环境共享同一份 data/ 目录。
```

冲突原因：
- 训练侧锁定 `transformers==4.31.0`、`accelerate==0.21.0`（见 [`pyproject.toml`](../model_release/llava/pyproject.toml:17)）。
- 仿真侧 `habitat-sim` 对 `numpy`、`quaternion`、`magnum` 及 Python 版本有独立约束，且 [`multisensory_simulator.py`](../simulator/multisensory_simulator.py:1) 强依赖 habitat-lab 的 `ShortestPathFollower`。

---

### 1.2 环境 A：训练环境（multiply-train）

#### 步骤
```bash
conda create -n multiply-train python=3.10 -y
conda activate multiply-train

# PyTorch（按本机 CUDA 选择，示例 CUDA 11.8）
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# 安装定制版 LLaVA（含多感官扩展）
cd model_release/llava
pip install -e .
pip install -e ".[train]"        # deepspeed==0.9.5, ninja, wandb

# fsdp_train.py / dataset.py 额外依赖
pip install easydict orjson tqdm
```

#### 验证清单
- [ ] `python -c "import torch; print(torch.cuda.is_available())"` → `True`
- [ ] `python -c "import transformers; print(transformers.__version__)"` → `4.31.0`
- [ ] 能加载基座模型：
  ```bash
  python -c "from huggingface_hub import snapshot_download; snapshot_download('liuhaotian/llava-v1.5-7b')"
  ```
- [ ] FSDP 相关 import 不报错（`torch.distributed.fsdp`）。

> ⚠️ **必须自行补齐**：[`fsdp_train.py`](../model_release/fsdp_train.py:19) `from distributed import ...` 的 `distributed.py` 模块缺失。准备阶段就应把它写好（参考 OpenFlamingo），实现：
> - `world_info_from_env()`：从 `LOCAL_RANK`/`RANK`/`WORLD_SIZE` 环境变量返回三元组。
> - `init_distributed_device(args)`：`init_process_group(backend=args.dist_backend)` 并设置 `cuda` device。

---

### 1.3 环境 B：仿真环境（multiply-sim）

#### 步骤
```bash
conda create -n multiply-sim python=3.9 -y
conda activate multiply-sim

# Habitat 仿真（含音频传播能力，audio sensor 需要 sound-spaces 版本的 habitat-sim）
conda install habitat-sim withbullet -c conda-forge -c aihabitat -y
pip install habitat-lab                # ShortestPathFollower / HabitatSimActions

# 几何 / 音频 / 视频 / 图像
pip install numpy-quaternion magnum scipy matplotlib opencv-python pandas
pip install librosa moviepy

# 资产接口
pip install objaverse                  # Objaverse 下载
pip install msclap                     # ObjectFolder 敲击音 CLAP 特征
```

#### 验证清单
- [ ] `python -c "import habitat_sim; print(habitat_sim.__version__)"`
- [ ] `python -c "import quaternion, magnum"` 无报错（注意：[`multisensory_simulator.py`](../simulator/multisensory_simulator.py:1) 注释强调 `import quaternion` 不可删，否则指针错误）。
- [ ] 音频传感器可用：检查 habitat-sim 是否编译了 `RLRAudioPropagation`（[`sim_conf`](../utils/config.py:74) 的 `AudioSensorSpec` 需要）。若用普通版 habitat-sim，需安装 **sound-spaces** 定制版才支持 audio sensor。

> ⚠️ **必须自行实现**：[`feature_extractor.py`](../simulator/feature_extractor.py:14) `from model.feature_encoder import LlaVa_Encoder` 缺失。该编码器在仿真环境里用 CLIP ViT-L/14 把裁剪图编码成 `[N,1024]` 特征。由于训练侧已装 LLaVA，可考虑：
> - 方案一：在仿真环境单独装 `clip`/`open_clip`，实现轻量 `LlaVa_Encoder.encode`。
> - 方案二：特征提取改到训练环境跑（解耦渲染与编码）。

---

### 1.4 环境冲突速查表

| 包 | 训练环境 | 仿真环境 | 备注 |
|----|----------|----------|------|
| python | 3.10 | 3.9 | habitat-sim 对 3.9 兼容更稳 |
| transformers | 4.31.0（锁定） | 不需要 | 训练强约束 |
| numpy | 跟随 torch | 跟随 habitat-sim | 两边版本可能不同 |
| quaternion | 不需要 | 必需 | 删了会段错误 |
| habitat-sim | 不需要 | 必需 | 仿真核心 |

---

## 2. 数据集准备

所有路径由 [`utils/config.py`](../utils/config.py:5) 定义，根目录为仓库下的 `data/`。

### 2.1 目标目录结构

```
data/
├── hm3d/                                 # ① HM3D 场景
│   ├── 00xxx-<id>/<id>.basis.glb
│   ├── 00xxx-<id>/<id>.semantic.glb
│   ├── 00xxx-<id>/<id>.semantic.txt
│   └── hm3d_annotated_train_basis.scene_dataset_config.json
├── new_hm3d_obj_bbox/                    # 原始房间物体 bbox
├── room_bboxes_revised_axis/             # 房间整体 bbox
├── bbox_with_added_objects/              # ② 注入 Objaverse 后的 bbox
├── bbox_with_added_objectfolder/         # ② 注入 ObjectFolder 后的 bbox
├── bbox_with_temperature/                # 带温度标注的 bbox
├── objaverse/                            # ③ Objaverse 类别清单
│   ├── selected_objaverse_lvis.txt
│   └── audio_objaverse.txt
├── object_folder/                        # ④ ObjectFolder 元数据
│   ├── objects.csv
│   └── abo_classes_3d.txt
├── ObjectFolder/                         # ④ ObjectFolder 3D 模型 + 音频
│   └── <id>/model.obj, results/, features/
├── audio_set/                            # ⑤ AudioSet
│   ├── ontology.json
│   ├── unbalanced_train_segments.csv
│   └── eval_segments.csv
├── sampled_data/                         # 阶段 A 输出
│   └── <scene>/grid_points.npy, <trail>.npy
├── feature_dict/                         # 训练用物体特征（阶段 A 生成）
│   └── <scene>/<id>.pt
└── task_template/                        # 任务模板
```

### 2.2 各数据集获取步骤

#### ① HM3D（场景，必需）
- 来源：<https://aihabitat.org/datasets/hm3d/>（需申请协议）
- 下载 **带语义标注的训练集**（semantic annotations），解压到 `data/hm3d/`。
- 关键文件：每个场景的 `*.basis.glb`（渲染）、`*.semantic.txt`（id→类别映射，[`grid_sampler.py`](../simulator/grid_sampler.py:105) 读取）、以及 `hm3d_annotated_train_basis.scene_dataset_config.json`（[`config.py`](../utils/config.py:39) 引用）。
- 体量：≈130 GB。

#### ② 房间/物体 bbox（必需）
- [`config.py`](../utils/config.py:9) 引用 `new_hm3d_obj_bbox`、`room_bboxes_revised_axis`、`bbox_with_added_objects` 等目录。
- 这些是 MultiPLY 作者预处理产物。若官方未释放，需要：
  - 从 HM3D 语义网格自行提取每个物体的 bbox（写脚本，按 `*.semantic.txt` 的 id 聚合点云包围盒）；
  - 注入物体后生成 `incremented_bboxes`（[`dataset_interface.py`](../utils/dataset_interface.py:90) 的 `multi_modal_scene_description` 读取该字段）。
- 注意坐标系：代码在 `(x,y,z)` 与 `(x,z,y)` 间反复转换（见 [`grid_sampler.py`](../simulator/grid_sampler.py:26)）。

#### ③ Objaverse（带音频/触觉物体，必需）
- 通过 [`Objaverse`](../utils/dataset_interface.py:234) 类按需下载，由 `objaverse` pip 包驱动。
- 类别白名单：`data/objaverse/selected_objaverse_lvis.txt`（精选）与 `audio_objaverse.txt`（带音频）。这两份清单需准备好（可来自官方或自定义 LVIS 子集）。
- 下载在运行采集脚本时惰性触发（[`get_objects`](../utils/dataset_interface.py:264)），无需预先全量下载。
- 体量：取决于选用类别数，数十~数百 GB。

#### ④ ObjectFolder（敲击声/材质，可选但推荐）
- 来源：<https://objectfolder.stanford.edu/>
- 3D 模型放 `data/ObjectFolder/<id>/`，元数据 `objects.csv`、`abo_classes_3d.txt` 放 `data/object_folder/`（[`ObjectFolder`](../utils/dataset_interface.py:317) 读取）。
- 预处理：
  ```bash
  # 在仿真环境执行（需 msclap）
  python -c "from utils.dataset_interface import ObjectFolder; o=ObjectFolder(); o.rotate_and_normalize(); o.embed_features()"
  ```
  - `rotate_and_normalize`：生成 `model_new.obj`（[行 419](../utils/dataset_interface.py:419)）。
  - `embed_features`：用 CLAP 把敲击音编码到 `features/*.pt`（[行 437](../utils/dataset_interface.py:437)）。

#### ⑤ AudioSet（环境音，可选）
- 下载 `ontology.json` 与 `unbalanced_train_segments.csv` / `eval_segments.csv` 到 `data/audio_set/`。
- 音频按需通过 [`AudioSet.get_audio`](../utils/dataset_interface.py:179) 调 `third_party/fetch_audio.sh` 从 YouTube 抓取（需准备 `third_party/youtube-dl`）。
- [`AudioSet`](../utils/dataset_interface.py:111) 已内置类别过滤（只保留乐器/家居声等，屏蔽人声/车辆）。

---

## 3. 数据准备的执行顺序（含产物校验）

```
Step 1  下载 HM3D → data/hm3d/                      ✔ 校验：能在 multiply-sim 加载某场景 glb
Step 2  准备 bbox 目录（官方或自提取）              ✔ 校验：room_bboxes_revised_axis/<scene>.json 存在
Step 3  准备 objaverse 类别清单 + objectfolder 元数据 ✔ 校验：Objaverse()/ObjectFolder() 可实例化
Step 4  (可选) 下载 AudioSet 元数据                  ✔ 校验：AudioSet(training_set=True) 打印类别树
Step 5  运行 build_grid.py → grid_points.npy        ✔ 校验：data/sampled_data/<scene>/grid_points.npy
Step 6  实现 LlaVa_Encoder → 跑特征提取 → feature_dict ✔ 校验：data/feature_dict/<scene>/<id>.pt
Step 7  构建 all_questions.json（阶段 B）           ✔ 校验：dataset.py 能成功 __getitem__
```

> 提示：Step 5/6/7 已属于"数据生成"而非"数据下载"，但它们是训练的前置依赖，故纳入准备计划。

---

## 4. 资源预估与风险

### 4.1 磁盘
| 数据 | 预估 |
|------|------|
| HM3D（语义训练集） | ~130 GB |
| Objaverse（按需子集） | 数十~数百 GB |
| ObjectFolder | 数百 GB |
| AudioSet 音频 | 按需，可控 |
| 采样特征 feature_dict | 数 GB ~ 数十 GB |
| **建议预留** | **≥ 1.5 TB** |

### 4.2 算力
- **训练**：LLaVA-7b 全参 + FSDP（`SHARD_GRAD_OP`，[`fsdp_train.py`](../model_release/fsdp_train.py:254)）+ fp16，建议 4~8 张 A100。batch_size=2/卡（[行 237](../model_release/fsdp_train.py:237)）。
- **仿真采集**：CPU/GPU 均可，720×720 三传感器 × 6 朝向 × 全场景网格点，单场景可能数小时，建议并行多进程分场景跑。

### 4.3 主要风险点（准备阶段就要预案）
1. **habitat-sim 音频支持**：普通 conda 版可能不含 `RLRAudioPropagation`，需 sound-spaces 定制版，否则 [`sim_conf`](../utils/config.py:74) 开 `audio=True` 会失败。当前采集脚本多以 `audio=False` 调用，可先跳过音频。
2. **bbox 数据是否开源**：若官方未释放预处理 bbox，自提取工作量较大，是复现的最大不确定点。
3. **缺失代码**：`distributed.py` 与 `LlaVa_Encoder` 必须在准备阶段补齐，否则后续全部阻塞。
4. **HuggingFace 访问**：下载 `liuhaotian/llava-v1.5-7b` 需稳定网络/镜像。

---

## 5. 准备阶段总 Checklist

技术栈：
- [ ] 创建并验证 `multiply-train` 环境（torch+CUDA、transformers==4.31、可加载 LLaVA-7b）
- [ ] 创建并验证 `multiply-sim` 环境（habitat-sim 可加载场景，quaternion/magnum 正常）
- [ ] 实现 `distributed.py`（world_info_from_env / init_distributed_device）
- [ ] 实现 `model/feature_encoder.py` 的 `LlaVa_Encoder`
- [ ] 确认 habitat-sim 是否需要音频版本（按是否使用环境音决定）

数据集：
- [ ] HM3D 语义训练集就位（含 scene_dataset_config.json）
- [ ] bbox 系列目录就位（room_bboxes / new_hm3d_obj_bbox / bbox_with_added_*）
- [ ] objaverse 类别清单 + objectfolder 元数据就位
- [ ] （可选）AudioSet 元数据与 youtube-dl 就位
- [ ] `data/` 目录结构与 [`config.py`](../utils/config.py:5) 完全一致

代码缺陷预修（来自 HOWTO 第 7 节）：
- [ ] 修正 [`dataset.py`](../model_release/dataset.py:98) 的 `datasetg` 笔误
- [ ] 补全温度 token（`TEMP_TOKEN` 注册 + `temperature_token_id` + 投影器）
- [ ] 统一相对路径到基于 [`config.py`](../utils/config.py:5) 的绝对路径

---

## 6. 与 HOWTO 的衔接

完成本准备计划后，即可进入 [`HOWTO_reproduce_zh.md`](HOWTO_reproduce_zh.md) 的：
- **第 4 节 阶段 A**：运行仿真采集生成 `feature_dict/`
- **第 5 节 阶段 B**：构建 `all_questions.json`
- **第 6 节 阶段 C**：FSDP 训练

建议先用 [`HOWTO_reproduce_zh.md`](HOWTO_reproduce_zh.md) 第 8 节的"假数据打通管线"策略验证训练骨架，再投入真实数据采集。
