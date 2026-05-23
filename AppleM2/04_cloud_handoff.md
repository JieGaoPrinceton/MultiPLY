# 04 · 云端交接清单（P5 全量训练 + P6 数据采集）

> 对应 [`Plan.md`](Plan.md) 的 **P5 / P6 阶段**。本文是把本地（M2）改造好的代码交接到云端 NVIDIA GPU 的操作清单。遵循"本地改代码调逻辑、云端出结果"的分工。

---

## 1. 交接前提（本地已完成）

- ✅ P0 环境（[`01_env_setup.md`](01_env_setup.md)）
- ✅ P1 设备抽象（[`patches/device_utils.py`](patches/device_utils.py)）
- ✅ P2 缺失模块桩（[`patches/distributed_stub.py`](patches/distributed_stub.py)）
- ✅ P3 冒烟测试通过（[`03_smoke_test.md`](03_smoke_test.md)）
- ✅ 改造方案（[`02_code_adaptation.md`](02_code_adaptation.md)）

云端要做的是：**把逻辑已验证的代码，恢复到 FSDP+fp16+NCCL 的生产配置上跑真实数据。**

---

## 2. 同步什么 / 不同步什么

| 类别 | 内容 | 同步方式 |
|------|------|----------|
| 代码 | 整个仓库（含 `AppleM2/patches/`） | Git |
| 小样本 | `AppleM2/data/fake_questions.json` | Git（仅供云端冒烟自检） |
| 配置 | `AppleM2/configs/` | Git |
| **大数据** | HM3D / feature_dict / checkpoint | **对象存储/云盘，不入 Git** |
| venv | `AppleM2/.venv/` | **不同步**（云端重建） |

> 务必给仓库加 `.gitignore`：忽略 `AppleM2/.venv/`、`data/hm3d/`、`data/feature_dict/`、`*.pt` 等大文件。

---

## 3. P5 云端全量训练

### 3.1 环境
按 [`../doc/PREP_techstack_dataset_zh.md`](../doc/PREP_techstack_dataset_zh.md) 第 1.2 节搭建 `multiply-train`（含 transformers==4.31.0、deepspeed、accelerate 等）。

### 3.2 恢复生产配置（关键）

云端**不要**设 `LOCAL_DEBUG`，使 [`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:1) 走原始路径：
- FSDP 包装（[行 249](../model_release/fsdp_train.py:249)）
- fp16 MixedPrecision（[行 214](../model_release/fsdp_train.py:214)）
- NCCL（[行 185](../model_release/fsdp_train.py:185)）

把 distributed 桩替换为真实实现：
```bash
# 用真实多卡实现替换桩（参考 OpenFlamingo 的 distributed.py）
# 或确保 distributed_stub.py 的 world_size>1 分支已起 init_process_group
cp AppleM2/patches/distributed_stub.py model_release/distributed.py
```

### 3.3 前置依赖检查
- [ ] `../../all_questions.json`（[`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:234)）路径正确——建议改为基于 [`../utils/config.py`](../utils/config.py:5) 的可控路径。
- [ ] `data/feature_dict/<scene>/<id>.pt`、`data/bboxes/` 已由 P6 采集生成。
- [ ] 修复 [`../model_release/dataset.py`](../model_release/dataset.py:1) 的已知缺陷（`temperature_token_id`、`datasetg` 笔误）——见 [`../doc/HOWTO_reproduce_zh.md`](../doc/HOWTO_reproduce_zh.md) 第 7 节 Checklist。

### 3.4 启动
```bash
cd model_release
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=true
torchrun --nnodes=1 --nproc_per_node=8 \
    fsdp_train.py --folder retrieval_attention3 --num_epochs=1000
```

### 3.5 验收（里程碑 P5）
- [ ] 真实数据上 loss 正常下降（loss1 语言建模 + loss2 注意力）。
- [ ] checkpoint 正常保存（[`save_checkpoint`](../model_release/fsdp_train.py:65) → `checkpoint_<epoch>.pt`）。

---

## 4. P6 云端数据采集

### 4.1 环境
搭建 `multiply-sim`（habitat-sim + habitat-lab + 音频版 sound-spaces）。

### 4.2 实现缺失的 `LlaVa_Encoder`
[`../simulator/feature_extractor.py`](../simulator/feature_extractor.py:14) 依赖 `model.feature_encoder.LlaVa_Encoder`，需实现：
- 输入：裁剪后的物体图像；
- 输出：`[N, 1024]` 特征（CLIP ViT-L/14）。

### 4.3 采集流程（阶段 A）
```bash
cd simulator
python build_grid.py          # 生成 grid_points.npy
python grid_sampler.py        # 场景扫描 + 点云重建
python feature_extractor.py   # 物体实例特征 -> feature_dict/
```

### 4.4 构建问答数据（阶段 B）
按 [`../doc/HOWTO_reproduce_zh.md`](../doc/HOWTO_reproduce_zh.md) 第 5 节的字段约定生成 `all_questions.json`。

### 4.5 验收（里程碑 P6）
- [ ] `data/feature_dict/<scene>/<id>.pt` 就位。
- [ ] `all_questions.json` 可被 [`../model_release/dataset.py`](../model_release/dataset.py:1) 正常读取。

---

## 5. 云端冒烟自检（交接后第一步）

到云端先用本地同款假数据快速验证代码可跑（无需真实数据）：
```bash
# 用真实模型路径前，先确认管线无 import/设备错误
LOCAL_DEBUG=1 python AppleM2/patches/local_train.py \
    --data AppleM2/data/fake_questions.json --device cuda --steps 3
```
预期：在 cuda 上得到与 M2 上一致的"双损失跑通"输出，证明设备抽象在 cuda 侧同样工作。

---

## 6. 回归保障

| 检查项 | 目的 |
|--------|------|
| 本地 mps + 云端 cuda 同跑 `local_train.py` 结果结构一致 | 验证 `get_device()` 抽象无副作用 |
| 不设 `LOCAL_DEBUG` 时 fsdp_train.py 行为与改造前一致 | 验证未破坏云端 FSDP 路径 |
| checkpoint 可被加载 | 验证 [`load_checkpoint`](../model_release/fsdp_train.py:55) 正常 |

---

## 7. 与其它文档

- 总纲：[`Plan.md`](Plan.md)
- 环境：[`01_env_setup.md`](01_env_setup.md)
- 改造：[`02_code_adaptation.md`](02_code_adaptation.md)
- 冒烟：[`03_smoke_test.md`](03_smoke_test.md)
- 复现全流程：[`../doc/HOWTO_reproduce_zh.md`](../doc/HOWTO_reproduce_zh.md)
- 环境与数据准备：[`../doc/PREP_techstack_dataset_zh.md`](../doc/PREP_techstack_dataset_zh.md)
