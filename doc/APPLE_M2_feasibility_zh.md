# 在 Apple M2 上跑通 MultiPLY 的可行性分析与适配计划

> 本文回答：**能否在 Apple M2（ARM64 + MPS，无 NVIDIA GPU、无 CUDA）上，通过替换相关库跑通本项目？**
>
> 结论先行（TL;DR）：
> - **完整复现（全量训练 + 仿真采集）**：❌ 不现实。
> - **训练管线在 MPS/CPU 上小规模跑通（debug 级）**：✅ 可行，但需改动多处 CUDA 硬编码并放弃 FSDP/fp16。
> - **仿真采集（Habitat-Sim）在 M2 上跑通**：⚠️ 部分可行（视觉/几何可），**音频传感器基本不可行**。
>
> 本文基于对源码中所有硬件强相关代码点的扫描得出，并给出可执行的替换/改造清单。

---

## 1. 为什么不能直接跑：硬件强相关代码点清单

通过全局扫描，项目对 NVIDIA/CUDA 的依赖集中在以下几类：

### 1.1 训练侧（model_release/）— CUDA 硬编码

| 类型 | 位置 | 问题 |
|------|------|------|
| `.to("cuda")` 字符串硬编码 | [`fsdp_train.py`](../model_release/fsdp_train.py:85)（85-95、109、113、123-127、149-158） | 字符串写死 `"cuda"`，M2 上会直接报错 |
| `torch.cuda.current_device()` | [`fsdp_train.py`](../model_release/fsdp_train.py:253) | MPS 无此概念 |
| `torch.cuda.empty_cache()` | [`fsdp_train.py`](../model_release/fsdp_train.py:61) | 需换成 `torch.mps.empty_cache()` 或移除 |
| NCCL 分布式后端 | [`fsdp_train.py`](../model_release/fsdp_train.py:185) | `nccl` 仅 NVIDIA；M2 单机应换 `gloo` 或干脆不用分布式 |
| fp16 混合精度 | [`fsdp_train.py`](../model_release/fsdp_train.py:214)、[行 105](../model_release/fsdp_train.py:105) | MPS 对 fp16 autocast 支持不完整，建议用 fp32 |
| FSDP | [`fsdp_train.py`](../model_release/fsdp_train.py:249) | FSDP 为多 GPU 设计，单机 MPS 无意义且不支持 |
| `device="cuda"` 默认值 | [`builder.py`](../model_release/llava/llava/model/builder.py:26)、[行 151](../model_release/llava/llava/model/builder.py:151) | 加载视觉塔时写死 cuda |

### 1.2 训练侧 — CUDA-only 第三方库（可绕过）

| 库 | 位置 | M2 状态 | 是否必需 |
|----|------|---------|----------|
| `flash_attn` | [`llama_flash_attn_monkey_patch.py`](../model_release/llava/llava/train/llama_flash_attn_monkey_patch.py:10)、[`train_mem.py`](../model_release/llava/llava/train/train_mem.py:6) | ❌ 无 Apple 版 | **否**（[`fsdp_train.py`](../model_release/fsdp_train.py:1) 这条训练路径不导入它，只有 `train_mem.py` 用） |
| `deepspeed` | [`llava_trainer.py`](../model_release/llava/llava/train/llava_trainer.py:14)、[`train.py`](../model_release/llava/llava/train/train.py:110) | ❌ CUDA-only | **否**（用 [`fsdp_train.py`](../model_release/fsdp_train.py:1) 训练就不走 `train.py`） |
| `bitsandbytes`（4/8bit 量化） | [`builder.py`](../model_release/llava/llava/model/builder.py:36) | ❌ 无 Apple 版 | **否**（只要 `load_8bit=load_4bit=False`） |
| `triton` flash attn（MPT） | [`flash_attn_triton.py`](../model_release/llava/llava/model/language_model/mpt/flash_attn_triton.py:337) | ❌ CUDA-only | **否**（仅 MPT 分支用，本项目用 LLaMA 分支） |

> 关键判断：**本项目的训练入口是 [`fsdp_train.py`](../model_release/fsdp_train.py:1)，并非 LLaVA 原版的 `train.py`/`train_mem.py`**。因此 flash-attn / deepspeed / triton 这些最难替换的库其实**不在必经路径上**，可以不安装。真正的障碍是 `.to("cuda")` 硬编码、FSDP 与 fp16。

### 1.3 仿真侧（simulator/）— 编译型 C++ 扩展

| 库 | 位置 | M2 状态 |
|----|------|---------|
| `habitat_sim` | 所有 simulator 文件 | ⚠️ 有 ARM/macOS 构建，但需源码编译，且功能受限 |
| `magnum` / `quaternion` | [`multisensory_simulator.py`](../simulator/multisensory_simulator.py:1)、[`grape_object.py`](../simulator/grape_object.py:3) | ⚠️ 随 habitat-sim 编译 |
| `habitat-lab`（ShortestPathFollower） | [`multisensory_simulator.py`](../simulator/multisensory_simulator.py:4) | ⚠️ 纯 python，可装 |
| **音频传感器** `RLRAudioPropagation` | [`config.py`](../utils/config.py:74) 的 `AudioSensorSpec` | ❌ 依赖 sound-spaces 的特殊构建，M2 上基本不可用 |
| `msclap`（CLAP，已设 `use_cuda=False`） | [`dataset_interface.py`](../utils/dataset_interface.py:443) | ✅ 已写明 CPU 模式，可用 |

---

## 2. 分场景可行性结论

### 场景一：仅"训练管线 debug 级跑通"（最现实）

目标：用**假数据 + MPS/CPU + fp32 + 去掉 FSDP**，让 [`fsdp_train.py`](../model_release/fsdp_train.py:1) 的 forward/backward/双损失能跑起来，验证逻辑正确性。

- 可行性：✅ **可行**。
- 限制：7B 模型在 M2 上即使 fp16 也需约 14GB+ 显存（统一内存），fp32 需 ~28GB。**建议 ≥32GB 内存的 M2 Pro/Max**，或换更小的基座模型（见 §3.5）。
- 速度：极慢，仅适合验证代码正确性，不适合真正训练。

### 场景二：完整训练（全量 LLaVA-7b）

- 可行性：❌ **不现实**。FSDP 多卡分片在单机 M2 无意义，fp16 在 MPS 上不稳定，7B 全参训练对统一内存压力极大，且无 NCCL。
- 替代：若只想要"能训练"，建议换 1.3B/2.7B 级别基座 + LoRA，但这已偏离原项目设定。

### 场景三：仿真数据采集（Habitat-Sim）

- 视觉/深度/语义/几何采集：⚠️ **理论可行**（habitat-sim 有 macOS arm64 构建），但需自行编译，且 [`build_grid.py`](../simulator/build_grid.py:1) / [`grid_sampler.py`](../simulator/grid_sampler.py:1) 渲染性能在 M2 上有限。
- 音频采集：❌ **不可行**。`AudioSensorSpec` + `RLRAudioPropagation`（[`config.py`](../utils/config.py:74)）依赖 sound-spaces 的特殊构建，目前对 Apple Silicon 支持缺失。代码当前多以 `audio=False` 调用，可绕过音频。

---

## 3. 适配改造清单（让训练管线在 M2 上跑通）

以下改动针对**场景一**。建议新建一个 `device` 抽象，而非全局替换字符串。

### 3.1 引入统一 device 选择

在 [`fsdp_train.py`](../model_release/fsdp_train.py:1) 顶部加入：

```python
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

DEVICE = get_device()
```

然后把所有 `.to("cuda")` 改为 `.to(DEVICE)`：
- [行 85-92](../model_release/fsdp_train.py:85)、[行 94-95](../model_release/fsdp_train.py:94)、[行 109](../model_release/fsdp_train.py:109)、[行 113](../model_release/fsdp_train.py:113)、[行 123-127](../model_release/fsdp_train.py:123)、[行 149-158](../model_release/fsdp_train.py:149)。

### 3.2 去掉 FSDP，改普通单机

将 [`main`](../model_release/fsdp_train.py:175) 中的 FSDP 包装（[行 249-257](../model_release/fsdp_train.py:249)）替换为：

```python
model = model.to(DEVICE)
# 不要 del vision_tower 之外的额外分布式逻辑
```

同时移除/跳过：
- [`init_distributed_device`](../model_release/fsdp_train.py:212)（M2 单机无需分布式；或用 `gloo` 后端起单进程）。
- [`save_checkpoint`](../model_release/fsdp_train.py:65) / [`load_checkpoint`](../model_release/fsdp_train.py:55) 中的 `FSDP.state_dict_type` 上下文，改成普通 `torch.save(model.state_dict(), ...)`。
- [`torch.distributed.barrier()`](../model_release/fsdp_train.py:57)、`DistributedSampler`（[行 236](../model_release/fsdp_train.py:236)）改成普通 `DataLoader(shuffle=True)`。

### 3.3 关闭 fp16，改 fp32

- [`load_pretrained_model`](../model_release/llava/llava/model/builder.py:42) 已在非量化分支用 `torch_dtype=torch.float32`，保持即可。
- 移除 [`MixedPrecision`/fpSixteen`](../model_release/fsdp_train.py:214) 与 [`torch.autocast(device_type="cuda")`](../model_release/fsdp_train.py:105)：MPS 上 autocast 支持有限，建议直接 fp32 前向；或用 `torch.autocast(device_type="cpu")` 测试。
- [`eval`](../model_release/fsdp_train.py:151) 里的 `.half()` 需去掉。

### 3.4 替换 CUDA 专有 API

- `torch.cuda.empty_cache()`（[行 61](../model_release/fsdp_train.py:61)）→ 删除，或 `if DEVICE=="mps": torch.mps.empty_cache()`。
- `torch.cuda.current_device()`（[行 253](../model_release/fsdp_train.py:253)）→ 随 FSDP 一起删除。

### 3.5 （强烈建议）换更小的基座模型

7B 在 M2 上调试成本极高。建议把 [`fsdp_train.py`](../model_release/fsdp_train.py:229) 的 `model_path` 临时换成小模型仅做逻辑验证，例如更小的 LLaMA 系列。注意：换模型后多感官投影器维度（[`llava_arch.py`](../model_release/llava/llava/model/llava_arch.py:38) 的 `hidden_size`）会自动适配 config，但权重需重新初始化。

### 3.6 不安装的 CUDA-only 库

确认 **不安装** 也能跑 [`fsdp_train.py`](../model_release/fsdp_train.py:1)：
- 不装 `flash_attn`（不导入 `train_mem.py`）。
- 不装 `deepspeed`（不走 `train.py`）。
- 不装 `bitsandbytes`（保持 `load_8bit=load_4bit=False`，见 [`builder.py`](../model_release/llava/llava/model/builder.py:32)）。

### 3.7 仍需自行补齐的缺失模块（与硬件无关）

- `distributed.py`（[`fsdp_train.py`](../model_release/fsdp_train.py:19)）—— 若去掉分布式，可写一个返回 `(0,0,1)` 的桩函数。
- `LlaVa_Encoder`（[`feature_extractor.py`](../simulator/feature_extractor.py:14)）—— 仅仿真采集需要。

---

## 4. M2 上的环境替换建议

### 4.1 训练环境（M2 / MPS）

```bash
conda create -n multiply-m2 python=3.10 -y
conda activate multiply-m2

# PyTorch 带 MPS（macOS arm64 官方轮子默认含 MPS）
pip install torch torchvision

# LLaVA 本体（去掉 train extra，避免 deepspeed）
cd model_release/llava
pip install -e .        # 不要执行 pip install -e ".[train]"

pip install easydict orjson tqdm
```

验证 MPS：
```bash
python -c "import torch; print(torch.backends.mps.is_available())"   # 期望 True
```

### 4.2 仿真环境（M2，可选且功能受限）

```bash
conda create -n multiply-sim-m2 python=3.9 -y
conda activate multiply-sim-m2
# habitat-sim 的 Apple Silicon 安装较复杂，优先尝试 conda：
conda install habitat-sim -c conda-forge -c aihabitat -y   # 若失败需源码编译
pip install habitat-lab numpy-quaternion magnum scipy opencv-python pandas librosa moviepy objaverse msclap
```

> 若 conda 安装 habitat-sim 在 arm64 失败，需从源码按官方 macOS 指南编译，且 **不要期待音频传感器可用**。

---

## 5. 现实建议

| 你的目标 | 推荐方案 |
|----------|----------|
| 只想读懂/验证训练逻辑 | 在 M2 上按 §3 改造，用假数据 + 小模型 + CPU/MPS + fp32 跑通 forward/backward |
| 想真正复现训练 | ❌ 别用 M2。租用 NVIDIA GPU（A100/3090）按 [`PREP_techstack_dataset_zh.md`](PREP_techstack_dataset_zh.md) 搭建 |
| 想跑仿真采集 | M2 可尝试视觉部分；音频部分务必在 Linux + sound-spaces 上做 |
| 折中方案 | M2 本地做代码改造与小规模 debug，云端 GPU 做全量训练/采集 |

### 一句话总结

> M2 上**通过替换库 + 改 CUDA 硬编码，可以让训练代码"跑起来"做调试**，但 **无法承担 7B 全量训练，也无法完整跑通带音频的仿真采集**。真正的复现仍需 NVIDIA GPU 与 Linux 环境。最务实的姿势是：**M2 改代码 + 调逻辑，云端 GPU 出结果。**

---

## 6. 与其它文档的关系

- 环境与数据准备总览：[`PREP_techstack_dataset_zh.md`](PREP_techstack_dataset_zh.md)
- 完整复现流程：[`HOWTO_reproduce_zh.md`](HOWTO_reproduce_zh.md)
- 项目介绍：[`README_zh.md`](README_zh.md)
