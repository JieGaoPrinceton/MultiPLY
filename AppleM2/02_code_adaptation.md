# 02 · 代码改造方案（P1 设备抽象 + P2 缺失模块）

> 对应 [`Plan.md`](Plan.md) 的 **P1 / P2 阶段**。本文记录如何把原项目中 CUDA 强绑定的训练代码改造为 `cuda/mps/cpu` 三态兼容，并补齐缺失模块。
>
> **核心设计约束**：以"加分支"而非"删功能"为原则，**不破坏云端原有 FSDP 训练能力**。

---

## 1. 改造对象与问题清单

来自 [`../doc/APPLE_M2_feasibility_zh.md`](../doc/APPLE_M2_feasibility_zh.md) 的扫描结论，[`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:1) 的硬件强绑定点：

| 问题 | 原始位置 | 改造方式 |
|------|----------|----------|
| `.to("cuda")` 硬编码 | [行 85-158](../model_release/fsdp_train.py:85) | 替换为 `.to(DEVICE)`，DEVICE 由 `get_device()` 决定 |
| `torch.cuda.current_device()` | [行 253](../model_release/fsdp_train.py:253) | `LOCAL_DEBUG` 时跳过 FSDP，不调用 |
| `torch.cuda.empty_cache()` | [行 61](../model_release/fsdp_train.py:61) | 改用 `empty_cache(device)`（条件分支） |
| NCCL 后端 | [行 185](../model_release/fsdp_train.py:185) | `LOCAL_DEBUG` 时不起分布式 |
| fp16 MixedPrecision | [行 214](../model_release/fsdp_train.py:214) | `LOCAL_DEBUG` 时 fp32，不包 FSDP |
| FSDP 包装 | [行 249](../model_release/fsdp_train.py:249) | `LOCAL_DEBUG` 时 `model.to(device)` 替代 |
| 缺失 `distributed` 模块 | [行 19](../model_release/fsdp_train.py:19) | 提供 `distributed_stub.py` |
| 缺失 `LlaVa_Encoder` | [`../simulator/feature_extractor.py`](../simulator/feature_extractor.py:14) | 仿真采集才需，P6 云端补 |

---

## 2. P1 设备抽象：[`patches/device_utils.py`](patches/device_utils.py)

提供统一接口，屏蔽硬件差异：

| 函数 | 作用 |
|------|------|
| `get_device(prefer="auto")` | 返回最佳设备：`cuda > mps > cpu`；可强制 |
| `is_cuda/is_mps(device)` | 设备类型判断 |
| `empty_cache(device)` | 跨设备缓存清理（cuda→`cuda.empty_cache`，mps→`mps.empty_cache`，cpu→no-op） |
| `autocast_ctx(device, enabled)` | 跨设备 autocast；MPS 默认关闭（fp16 支持不全） |
| `device_summary()` | 打印环境自检信息 |

实测自检（M2）：
```
selected device : mps
cuda available  : False
mps available   : True
torch version   : 2.12.0
```

### 如何套用到原 fsdp_train.py（云端不破坏）

推荐在 [`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:1) 顶部加入：

```python
import os
LOCAL_DEBUG = os.environ.get("LOCAL_DEBUG", "0") == "1"

if LOCAL_DEBUG:
    from device_utils import get_device, empty_cache
    DEVICE = get_device()
else:
    DEVICE = "cuda"   # 云端原行为不变
```

然后：
- 所有 `.to("cuda")` → `.to(DEVICE)`；
- `torch.cuda.empty_cache()` → `empty_cache(DEVICE)`；
- FSDP/MixedPrecision/NCCL 段用 `if not LOCAL_DEBUG:` 包裹，本地走 `model = model.to(DEVICE)`。

> 这样：`LOCAL_DEBUG=1` 走本地 mps/cpu + fp32 + 单机；不设则完全保持云端 FSDP+fp16+NCCL 原样。

---

## 3. P2 缺失模块补齐

### 3.1 [`patches/distributed_stub.py`](patches/distributed_stub.py)

补齐 [`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:19) 的 `from distributed import ...`：

| 函数 | 本地行为 | 云端行为 |
|------|----------|----------|
| `world_info_from_env()` | 读环境变量，默认 `(0, 0, 1)` | 多卡时读真实 rank/world_size |
| `init_distributed_device(args)` | 返回 mps/cpu，不起 process group | cuda 多卡时 `init_process_group` |

部署方式（二选一）：
```bash
# 方式 A：复制为 model_release/distributed.py
cp AppleM2/patches/distributed_stub.py model_release/distributed.py

# 方式 B：加入 PYTHONPATH 后改 import
export PYTHONPATH=AppleM2/patches:$PYTHONPATH
# 并把 fsdp_train.py 的 import 改为：import distributed_stub as distributed
```

> 云端多卡需把桩替换为真实实现（参考 OpenFlamingo 的 `distributed.py`）。桩已预留 `world_size > 1` 时调用 `init_process_group` 的分支，便于平滑升级。

### 3.2 `LlaVa_Encoder`（暂缓）

[`../simulator/feature_extractor.py`](../simulator/feature_extractor.py:14) 依赖的 `model.feature_encoder.LlaVa_Encoder` 仅在**仿真采集**时需要，本地 debug 不涉及，按 [`Plan.md`](Plan.md) 放到 P6 云端实现（CLIP ViT-L/14 → 1024 维）。

---

## 4. 本地落地：[`patches/local_train.py`](patches/local_train.py)

为避免直接改动原 [`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:1)（保持其云端纯净），本地用一份独立的 `local_train.py`，它：

1. 用 `get_device()` 选设备（实测 mps）。
2. 内联 `LocalMultisensoryDataset`，缺特征用 `torch.randn` 占位，**规避原 [`../model_release/dataset.py`](../model_release/dataset.py:1) 的缺陷**：
   - 未定义的 `temperature_token_id`（[行 179](../model_release/dataset.py:179)）；
   - `datasetg` 路径笔误（[行 98](../model_release/dataset.py:98)）；
   - 缺特征即 `except` 静默回退（[行 212](../model_release/dataset.py:212)）。
3. 用 `MockMultiplyModel`（4.89M）复刻 [`../model_release/llava/llava/model/llava_arch.py`](../model_release/llava/llava/model/llava_arch.py:104) 的特征插入 + [`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:111) 的双损失。

> 关系：`local_train.py` 是"逻辑验证沙盒"；真正训练仍用云端 `fsdp_train.py`（套用第 2 节的 `LOCAL_DEBUG` 改造后可双向兼容）。

---

## 5. 改造前后对照

| 维度 | 原 fsdp_train.py（云端） | local_train.py（本地 M2） |
|------|-------------------------|---------------------------|
| 设备 | 写死 `"cuda"` | `get_device()` → mps/cpu |
| 并行 | FSDP + NCCL | 单机，无分布式 |
| 精度 | fp16 MixedPrecision | fp32 |
| 模型 | LLaVA-7b | MockMultiplyModel 4.89M |
| 数据 | 真实 all_questions.json | 假数据 + randn 占位 |
| 目的 | 出训练结果 | 验证逻辑正确性 |

---

## 6. 验收

- ✅ `device_utils.py` 在 M2 正确识别 mps。
- ✅ `distributed_stub.py` 提供可用的单机桩。
- ✅ `local_train.py` 在 mps 上跑通 forward/双损失/backward（详见 [`03_smoke_test.md`](03_smoke_test.md)）。

## 下一步

云端套用第 2 节的 `LOCAL_DEBUG` 改造，按 [`04_cloud_handoff.md`](04_cloud_handoff.md) 恢复 FSDP+fp16+NCCL 跑全量训练。
