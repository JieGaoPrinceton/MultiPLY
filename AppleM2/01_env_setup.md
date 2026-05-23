# 01 · 本地环境搭建（Apple M2）

> 对应 [`Plan.md`](Plan.md) 的 **P0 阶段**。目标：在 Apple M2 上建立一个干净、可用 MPS 的本地 Python 环境，用于代码改造与小规模逻辑 debug。

## 背景：为什么不能直接用系统 Python

实测系统环境存在两个问题（已验证）：

1. **系统 Python 为 3.13.3**，对 `transformers==4.31.0` 等老版本兼容性差。
2. **全局 torch 存在 OpenMP 冲突**：
   ```
   OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
   Abort trap: 6
   ```
   直接 `import torch` 即崩溃。

因此必须用**独立虚拟环境**隔离。

## 方案：uv + Python 3.10 venv

本机已具备：
- `/opt/homebrew/bin/python3.10`（Homebrew）
- `uv`（`/Users/mac/.local/bin/uv`）

### 步骤

```bash
cd /Users/mac/code/MultiPLY

# 1) 创建 Python 3.10 虚拟环境
uv venv AppleM2/.venv --python 3.10

# 2) 安装本地冒烟测试所需的最小依赖
#    冒烟测试用 mock 模型，只需要 torch + easydict
uv pip install --python AppleM2/.venv/bin/python torch easydict
```

> 说明：完整训练依赖（`transformers==4.31.0`、`tokenizers`、`sentencepiece` 等）在 arm64 上需从源码构建，安装很慢，且**本地冒烟测试并不需要**。这些重型依赖留到云端按 [`../doc/PREP_techstack_dataset_zh.md`](../doc/PREP_techstack_dataset_zh.md) 安装。

### 验收（实测结果）

```bash
AppleM2/.venv/bin/python -c "import torch, easydict; print('torch', torch.__version__); print('mps', torch.backends.mps.is_available())"
```

实测输出：
```
torch 2.12.0
mps True
```

✅ **MPS 可用**，环境就绪。

### 设备自检

```bash
cd AppleM2/patches
../.venv/bin/python device_utils.py
```

实测输出：
```
selected device : mps
cuda available  : False
mps available   : True
torch version   : 2.12.0
```

## 环境信息汇总

| 项 | 值 |
|----|-----|
| venv 路径 | `AppleM2/.venv/` |
| Python | 3.10.17 |
| torch | 2.12.0（含 MPS） |
| 默认设备 | `mps` |
| 解释器 | `AppleM2/.venv/bin/python` |

## 下一步

进入 [`03_smoke_test.md`](03_smoke_test.md) 运行假数据冒烟测试。
