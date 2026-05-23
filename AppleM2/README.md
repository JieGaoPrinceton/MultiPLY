# MultiPLY · Apple M2 自包含项目

> 本目录是 MultiPLY 在 **Apple M2（ARM64 + MPS）** 上的完整、自包含工作区。
> 遵循理念：**M2 本地做代码改造 + 小规模逻辑 debug，云端 NVIDIA GPU 做全量训练与数据采集。**
>
> 原项目代码中"不需改动"的部分**原样拷贝**到 [`project/`](project)；"需改动"的文件**改名加 `_m2`** 以区分原版。

---

## 1. 目录总览

```
AppleM2/
├── README.md                 # 本文件：项目总入口
├── Plan.md                   # 工作规划总纲（P0–P7 里程碑）
├── 01_env_setup.md           # 环境搭建（实测 torch 2.12.0 / MPS）
├── 02_code_adaptation.md     # 代码改造方案（设备抽象 + 缺失模块）
├── 03_smoke_test.md          # 冒烟测试 + 真实模型 token 注册验证
├── 04_cloud_handoff.md       # 云端训练/采集交接清单
│
├── configs/
│   └── local_debug.yaml      # 本地 debug 配置（小模型/小 batch/fp32/no-FSDP）
├── data/
│   └── fake_questions.json   # 假数据（冒烟测试用）
├── patches/                  # 独立补丁/工具（逻辑验证沙盒）
│   ├── device_utils.py       # 设备抽象 get_device()
│   ├── distributed_stub.py   # 缺失 distributed 模块的单机桩
│   ├── make_fake_questions.py# 生成假问答数据
│   ├── local_train.py        # 纯 mock 端到端冒烟脚本
│   └── verify_token_registration.py  # 真实 LLaMA 多感官 token 注册验证
│
└── project/                  # ★ 自包含的可运行项目本体
    ├── model_release/
    │   ├── llava/            # [原样拷贝] 定制版 LLaVA 包
    │   ├── device_utils.py   # [新增] 设备抽象（cuda/mps/cpu）
    │   ├── distributed.py    # [新增] distributed 桩（补原项目缺失模块）
    │   ├── dataset_m2.py     # [改动版] 原 dataset.py 的修复版
    │   └── fsdp_train_m2.py  # [改动版] 原 fsdp_train.py 的 M2 适配版
    ├── utils/                # [原样拷贝] 通用工具
    └── simulator/            # [原样拷贝] 仿真模块（云端采集用）
```

---

## 2. 原样拷贝 vs 改名加 M2

### 原样拷贝（不需改动）
| 内容 | 位置 | 说明 |
|------|------|------|
| LLaVA 包 | [`project/model_release/llava/`](project/model_release/llava) | 模型/分词器/投影器等，与硬件无关 |
| 通用工具 | [`project/utils/`](project/utils) | 点云/配置/数据接口 |
| 仿真模块 | [`project/simulator/`](project/simulator) | habitat 采集，云端用 |

### 改名加 `_m2`（需改动）
| 原文件 | M2 版 | 改动要点 |
|--------|-------|----------|
| `model_release/fsdp_train.py` | [`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py) | 去 CUDA 硬编码 / 去 FSDP·NCCL·fp16 / 设备抽象 / 支持 mock 或真实模型 |
| `model_release/dataset.py` | [`project/model_release/dataset_m2.py`](project/model_release/dataset_m2.py) | 修复 `temperature_token_id` 未定义、`datasetg` 笔误、缺特征崩溃、裸 except |

### 新增（补原项目缺失）
| 文件 | 作用 |
|------|------|
| [`project/model_release/device_utils.py`](project/model_release/device_utils.py) | `get_device()` 屏蔽 cuda/mps/cpu 差异 |
| [`project/model_release/distributed.py`](project/model_release/distributed.py) | 补 [原 fsdp_train.py](project/model_release/fsdp_train_m2.py) 缺失的 `distributed` 模块 |

---

## 3. 快速开始

### 3.1 环境（一次性）
```bash
cd /Users/mac/code/MultiPLY
uv venv AppleM2/.venv --python 3.10
uv pip install --python AppleM2/.venv/bin/python torch easydict
# 需真实 tokenizer / 模型时（经代理）：
export http_proxy=http://127.0.0.1:6984 https_proxy=http://127.0.0.1:6984
uv pip install --python AppleM2/.venv/bin/python \
    "transformers==4.31.0" "tokenizers>=0.12.1,<0.14" sentencepiece \
    "accelerate==0.21.0" "huggingface_hub<0.18" protobuf orjson "einops==0.6.1" timm
```

### 3.2 生成假数据
```bash
cd AppleM2/patches
../.venv/bin/python make_fake_questions.py --out ../data/fake_questions.json --n 8 --scene_objs 6
```

### 3.3 运行训练（自包含项目本体，实测通过）
```bash
cd AppleM2/project/model_release
../../.venv/bin/python fsdp_train_m2.py \
    --data /Users/mac/code/MultiPLY/AppleM2/data/fake_questions.json --mock --steps 3
```
实测输出（MPS）：
```
==> device: mps
==> 使用 MockMultiplyModel（逻辑验证，无需下载 7B 权重）
[step 0] loss=20.5085 loss1=10.6500 loss2=9.8585
[step 1] loss=10.9759 loss1=10.6662 loss2=0.3098
[step 2] loss=14.4199 loss1=10.6775 loss2=3.7424
✅ fsdp_train_m2 训练流程跑通
```

### 3.4 真实模型 token 注册验证（可选）
```bash
cd AppleM2/patches
../.venv/bin/python verify_token_registration.py
```

---

## 4. 本地 vs 云端的代码切换

`fsdp_train_m2.py` 是**本地 M2 版**（fp32 / 单机 / mock 或小模型）。
云端全量训练仍用原仓库的 `model_release/fsdp_train.py`（FSDP + fp16 + NCCL + 7B），
两者共享同一套 [`llava`](project/model_release/llava) 包与改造思路，详见 [`04_cloud_handoff.md`](04_cloud_handoff.md)。

| 维度 | 本地 `fsdp_train_m2.py` | 云端 `fsdp_train.py` |
|------|------------------------|----------------------|
| 设备 | `get_device()`（mps/cpu） | cuda |
| 并行 | 单机 | FSDP + NCCL |
| 精度 | fp32 | fp16 |
| 模型 | mock / 小模型 | LLaVA-7b |
| 数据 | 假数据 + randn 占位 | 真实 feature_dict |

---

## 5. 相关文档
- 规划总纲：[`Plan.md`](Plan.md)
- 环境搭建：[`01_env_setup.md`](01_env_setup.md)
- 改造方案：[`02_code_adaptation.md`](02_code_adaptation.md)
- 冒烟测试：[`03_smoke_test.md`](03_smoke_test.md)
- 云端交接：[`04_cloud_handoff.md`](04_cloud_handoff.md)
- 可行性分析：[`../doc/APPLE_M2_feasibility_zh.md`](../doc/APPLE_M2_feasibility_zh.md)
