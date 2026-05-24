# MultiPLY 在 Apple M2 上的工作规划（Plan.md）

> 核心理念（最务实的姿势）：
> **M2 本地负责"代码改造 + 小规模逻辑 debug"，云端 NVIDIA GPU 负责"全量训练 + 数据采集"。**
>
> 本文档是 [`AppleM2/`](.) 目录的总纲，规划整个工作流的阶段、产物、分工与里程碑。具体技术依据见 [`../doc/APPLE_M2_feasibility_zh.md`](../doc/APPLE_M2_feasibility_zh.md)，复现全流程见 [`../doc/HOWTO_reproduce_zh.md`](../doc/HOWTO_reproduce_zh.md)，环境与数据准备见 [`../doc/PREP_techstack_dataset_zh.md`](../doc/PREP_techstack_dataset_zh.md)。

---

## 1. 总体策略：本地 / 云端职责切分

```
┌────────────────────────────┐         ┌────────────────────────────┐
│  本地 Apple M2 (MPS/CPU)    │         │  云端 NVIDIA GPU (Linux)    │
│  ─────────────────────────  │  代码    │  ─────────────────────────  │
│  • 代码改造（去 CUDA 硬编码）│ ──同步→ │  • 全量 7B FSDP 训练        │
│  • 设备抽象 get_device()     │         │  • 大规模仿真数据采集        │
│  • 假数据打通 forward/loss   │ ←结果── │  • feature_dict / 问答数据   │
│  • 小模型逻辑 debug          │  权重    │  • checkpoint 产出           │
│  • 单元测试 / 冒烟测试       │         │                            │
└────────────────────────────┘         └────────────────────────────┘
        Git 仓库作为同步媒介（代码 + 配置 + 小样本数据）
```

**分工原则：**
- 凡是"逻辑正确性"问题 → 本地 M2 解决（快速迭代、便宜）。
- 凡是"算力 / 显存 / 真实数据规模"问题 → 云端解决。
- 本地与云端**共用同一套代码**，靠 `get_device()` 抽象屏蔽硬件差异，避免维护两份代码。

---

## 2. 阶段划分与里程碑

> **进度概览：本地阶段 P0–P4 已全部完成 ✅；云端阶段 P5–P7 待启动 ⬜。**

| 阶段 | 状态 | 名称 | 执行位置 | 关键产物 | 里程碑（验收标准 / 实测） |
|------|------|------|----------|----------|--------------------|
| P0 | ✅ 完成 | 环境搭建 | 本地 + 云端 | 本地 venv | ✅ 本地 torch 2.12.0，`mps.is_available()`=True（独立 venv 绕开系统 OpenMP 崩溃）；云端待搭 |
| P1 | ✅ 完成 | 代码改造（设备抽象） | 本地 | 可切换 cuda/mps/cpu 的脚本 | ✅ [`device_utils.py`](patches/device_utils.py) 实测识别 mps；[`local_train.py`](patches/local_train.py) 三态可切 |
| P2 | ✅ 完成 | 缺失模块补齐 | 本地 | `distributed` 桩 | ✅ [`distributed_stub.py`](patches/distributed_stub.py) 补齐，import 不再报错（`LlaVa_Encoder` 按计划留 P6 云端） |
| P3 | ✅ 完成 | 假数据冒烟测试 | 本地 | 假数据 + 跑通 1 step | ✅ 本地 MPS forward+backward+双损失跑通，loss 有限值（15.5→11.6→13.0） |
| P4 | ✅ 完成 | 小模型逻辑 debug | 本地 | 小基座验证 | ✅ mock 模型验证双损失；真实 LLaMA 验证多感官 token 注册（7 token / id 唯一 / embedding resize / 位置定位 / 特征插入） |
| P5 | ⬜ 待启动 | 云端全量训练 | 云端 | checkpoint_*.pt | 真实数据上 loss 正常下降（见 [`04_cloud_handoff.md`](04_cloud_handoff.md) §3） |
| P6 | ⬜ 待启动 | 云端数据采集 | 云端 | feature_dict / 问答数据 | 阶段 A/B 产物就位；需实现 `LlaVa_Encoder` |
| P7 | ⬜ 待启动 | 评估与回归 | 本地(小) + 云端(全) | 精度报告 | eval 精度可复现 |

---

## 3. AppleM2 目录规划（已全部落地）

本目录已演进为"补丁沙盒 + 自包含项目本体"双层结构，全部文件已产出：

```
AppleM2/
├── Plan.md                      # [done] 本文件：总纲
├── README.md                    # [done] 项目总入口（目录总览 / 快速开始）
├── 01_env_setup.md              # [done] P0：M2 环境搭建步骤 + 实测结果
├── 02_code_adaptation.md        # [done] P1-P2：设备抽象 + 缺失模块改造方案
├── 03_smoke_test.md             # [done] P3-P4：假数据冒烟测试与逻辑 debug
├── 04_cloud_handoff.md          # [done] P5-P6：云端训练/采集交接清单
├── patches/                     # [done] 独立补丁/工具（逻辑验证沙盒）
│   ├── device_utils.py          # [done] get_device() 等设备抽象（实测识别 mps）
│   ├── distributed_stub.py      # [done] 缺失 distributed 模块的本地桩
│   ├── make_fake_questions.py   # [done] 生成最小假问答数据
│   ├── local_train.py           # [done] 纯 mock 端到端冒烟脚本
│   └── verify_token_registration.py  # [done] 真实 LLaMA 多感官 token 注册验证
├── configs/                     # [done] 本地 debug 配置
│   └── local_debug.yaml         # [done] 小模型 / 小 batch / fp32 / no-FSDP
├── data/                        # [done] 假数据（冒烟测试用）
│   └── fake_questions.json
├── project/                     # [done] ★ 自包含的可运行项目本体
│   ├── model_release/
│   │   ├── llava/               # [原样拷贝] 定制版 LLaVA 包
│   │   ├── device_utils.py      # [新增] 设备抽象（cuda/mps/cpu）
│   │   ├── distributed.py       # [新增] distributed 桩（补原项目缺失模块）
│   │   ├── dataset_m2.py        # [改动版] 原 dataset.py 的修复版
│   │   └── fsdp_train_m2.py     # [改动版] 原 fsdp_train.py 的 M2 适配版
│   ├── utils/                   # [原样拷贝] 通用工具
│   └── simulator/               # [原样拷贝] 仿真模块（云端采集用）
└── .venv/                       # 本地虚拟环境（不入 Git）
```

> 说明：
> - `patches/` 是**逻辑验证沙盒**（独立小脚本，用于快速验证单点逻辑）；
> - `project/` 是**自包含项目本体**（可直接运行的 M2 适配版训练流程，详见 [`README.md`](README.md)）；
> - 原项目"不需改动"的部分原样拷贝进 `project/`，"需改动"的文件**改名加 `_m2`** 以区分原版。
> - 冒烟测试已在 M2 的 MPS 上实测跑通（见 [`README.md`](README.md) §3.3）。

---

## 4. 各阶段详细规划

### P0 环境搭建

**本地 M2（multiply-m2）**
- Python 3.10 + 官方带 MPS 的 `torch`/`torchvision`。
- 安装 `model_release/llava`（`pip install -e .`，**不装** `.[train]` 以避开 deepspeed）。
- 附加 `easydict orjson tqdm`。
- 验收：`python -c "import torch;print(torch.backends.mps.is_available())"` → True。

**云端 GPU（multiply-train / multiply-sim）**
- 按 [`../doc/PREP_techstack_dataset_zh.md`](../doc/PREP_techstack_dataset_zh.md) 第 1 节搭建双环境。

### P1 代码改造（设备抽象）

目标：消灭原 `model_release/fsdp_train.py` 中的 CUDA 硬编码，使其支持 `cuda/mps/cpu` 三态。产物为自包含项目本体的 [`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py) + [`project/model_release/device_utils.py`](project/model_release/device_utils.py)。

要点（详见 [`02_code_adaptation.md`](02_code_adaptation.md)）：
- 新增 `get_device()`（[`project/model_release/device_utils.py`](project/model_release/device_utils.py)），把所有 `.to("cuda")` 替换为 `.to(DEVICE)`。
- 增加 `LOCAL_DEBUG` / `--mock` 开关：开启时**跳过 FSDP**、改 fp32、用普通 `DataLoader`。
- `torch.cuda.empty_cache()` / `current_device()` 做条件分支。
- 保持云端路径不变（云端仍用原仓库 `fsdp_train.py` 走 FSDP + fp16 + NCCL）。

> 设计约束：**不破坏云端原有训练能力**。改造以"加分支 / 另存 `_m2` 版"而非"删功能"为原则。

### P2 缺失模块补齐

- [`project/model_release/distributed.py`](project/model_release/distributed.py)：本地 debug 用桩（`world_info_from_env()` 返回 `(0,0,1)`，`init_distributed_device` 直接返回 mps/cpu device）；云端用真实实现。补丁沙盒对应 [`patches/distributed_stub.py`](patches/distributed_stub.py)。
- [`project/model_release/dataset_m2.py`](project/model_release/dataset_m2.py)：修复原 `dataset.py` 的 `temperature_token_id` 未定义、`datasetg` 笔误、缺特征崩溃、裸 except。
- `LlaVa_Encoder`（[`project/simulator/feature_extractor.py`](project/simulator/feature_extractor.py:14)）：仿真采集才需要，本地可暂缓，放到 P6 云端补。

### P3 假数据冒烟测试

- 用 [`patches/make_fake_questions.py`](patches/make_fake_questions.py) 生成几条最小样本（利用 [`project/model_release/dataset_m2.py`](project/model_release/dataset_m2.py:70) 在缺特征时返回 `torch.randn` 占位的特性）。
- 目标：本地 MPS 上跑通 1 个 training step，确认 forward / 双损失 / backward 无异常、loss 为有限值。
- 自包含本体入口：[`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py)（`--mock --steps 3`，实测见 [`README.md`](README.md:88)）。

### P4 小模型逻辑 debug

- 用 mock / 小基座验证 [`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py)：
  - 多感官 token 注册（[`patches/verify_token_registration.py`](patches/verify_token_registration.py) 经代理下载真实 LLaMA 验证）；
  - 特征插入逻辑（[`project/model_release/llava/`](project/model_release/llava) 模型架构）；
  - 物体选择注意力损失（双损失分支，见 [`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py)）。

### P5 云端全量训练

- 同步本地改造后的代码到云端，`LOCAL_DEBUG=False`，恢复 FSDP+fp16+NCCL。
- 用真实 `all_questions.json` + `feature_dict/` 训练，产出 `checkpoint_*.pt`。

### P6 云端数据采集

- 在云端 Linux + habitat-sim（含 sound-spaces 音频版）跑阶段 A：[`build_grid.py`](../simulator/build_grid.py:1) → [`grid_sampler.py`](../simulator/grid_sampler.py:1) → 特征提取。
- 实现 `LlaVa_Encoder` 后产出 `feature_dict/`，再构建 `all_questions.json`。

### P7 评估与回归

- 本地用小模型 + 假数据跑 [`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py) 的评估逻辑；云端跑全量精度。

---

## 5. 同步与协作机制

- **代码同步**：Git 为唯一真相源。设备差异全部由 `get_device()` / `LOCAL_DEBUG` 吸收，禁止本地/云端各改一份。
- **本地/云端代码对应**：本地用自包含本体 [`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py)（fp32 / 单机 / mock 或小模型），云端用原仓库 `model_release/fsdp_train.py`（FSDP + fp16 + NCCL + 7B），二者共享同一套 [`project/model_release/llava/`](project/model_release/llava) 包与改造思路（详见 [`README.md`](README.md:112)）。
- **数据同步**：小样本（冒烟测试用）入仓；大数据（HM3D / feature_dict / checkpoint）走对象存储或云盘，不入 Git。
- **配置分离**：本地 debug 配置（小模型、batch=1、fp32、no-FSDP）与云端生产配置（7B、FSDP、fp16）分别放 `configs/`。

---

## 6. 风险与对策

| 风险 | 影响 | 对策 |
|------|------|------|
| M2 统一内存不足以载入 7B | P3/P4 跑不动 | 本地一律用小模型 debug，7B 只在云端 |
| MPS 对 fp16/autocast 支持不全 | 本地数值异常 | 本地强制 fp32，autocast 仅云端开 |
| habitat-sim 在 M2 难编译/无音频 | P6 无法本地做 | 仿真采集全部放云端 Linux |
| 改造破坏云端训练路径 | P5 回归失败 | 以"加 LOCAL_DEBUG 分支"方式改造，保留原 FSDP 路径 |
| 缺失模块（distributed/Encoder） | 全程阻塞 | P2 优先补桩，真实实现按需在云端完善 |

---

## 7. 下一步行动

**已完成（本地 P0–P4 全部通过 + 第 3 部分目录全部落地）：**
1. ✅ 创建 [`Plan.md`](Plan.md)（本文件）+ [`README.md`](README.md) 项目总入口。
2. ✅ [`01_env_setup.md`](01_env_setup.md)：M2 环境搭建（实测 torch 2.12.0，MPS 可用）。
3. ✅ [`02_code_adaptation.md`](02_code_adaptation.md) + [`patches/device_utils.py`](patches/device_utils.py) + [`patches/distributed_stub.py`](patches/distributed_stub.py)。
4. ✅ [`03_smoke_test.md`](03_smoke_test.md) + [`patches/make_fake_questions.py`](patches/make_fake_questions.py) + [`patches/local_train.py`](patches/local_train.py)。
5. ✅ [`04_cloud_handoff.md`](04_cloud_handoff.md)：云端训练/采集交接清单。
6. ✅ [`configs/local_debug.yaml`](configs/local_debug.yaml) 本地 debug 配置。
7. ✅ 自包含项目本体落地：[`project/model_release/fsdp_train_m2.py`](project/model_release/fsdp_train_m2.py)、[`project/model_release/dataset_m2.py`](project/model_release/dataset_m2.py)、[`project/model_release/device_utils.py`](project/model_release/device_utils.py)、[`project/model_release/distributed.py`](project/model_release/distributed.py)，并原样拷贝 [`project/model_release/llava/`](project/model_release/llava)、[`project/utils/`](project/utils)、[`project/simulator/`](project/simulator)。
8. ✅ P3 冒烟测试在 MPS 上跑通（forward / 双损失 / backward），自包含本体 `fsdp_train_m2.py --mock --steps 3` 实测通过（见 [`README.md`](README.md:88)）。
9. ✅ P4 真实模型验证：[`patches/verify_token_registration.py`](patches/verify_token_registration.py) 经代理下载真实 LLaMA，验证多感官 token 注册全部通过（transformers 4.31.0 等依赖已装）。

**下一步（云端 P5–P7）：**
- ⬜ P5 云端全量训练（恢复 FSDP+fp16+NCCL，见 [`04_cloud_handoff.md`](04_cloud_handoff.md) 第 3 节）。
- ⬜ P6 云端数据采集（实现 `LlaVa_Encoder`，产出 feature_dict / all_questions.json）。
- ⬜ P7 评估与回归。

> 推进顺序遵循 P0 → P7。每完成一个阶段，更新本文件第 2 节里程碑表的验收状态。
