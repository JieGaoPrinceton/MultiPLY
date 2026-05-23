# 03 · 本地冒烟测试与逻辑 debug（Apple M2）

> 对应 [`Plan.md`](Plan.md) 的 **P3 / P4 阶段**。目标：在 M2（MPS）上用**假数据 + mock 模型**跑通 MultiPLY 训练的核心数据流，验证逻辑正确性，无需下载 7B 权重。

## 这一步验证了什么

MultiPLY 训练的关键逻辑（来自 [`../model_release/fsdp_train.py`](../model_release/fsdp_train.py:80)）包括：

1. **多感官特征插入**：把 scene/visual/tactile/sound 特征经各自投影器映射后，插入到 token embedding 的对应位置（对齐 [`../model_release/llava/llava/model/llava_arch.py`](../model_release/llava/llava/model/llava_arch.py:104)）。
2. **loss1 语言建模损失**：仅对 "Answer:" 之后的 token 计算（用 token id `22550` 定位）。
3. **loss2 物体选择注意力损失**：最后一层隐状态与场景特征点积 → 带权 `binary_cross_entropy_with_logits`（`pos_weight=5`）。
4. **总损失** = loss1 + loss2，反向传播。

本地用 [`patches/local_train.py`](patches/local_train.py) 的 `MockMultiplyModel`（4.89M 参数）复刻上述数据流，规避了：
- 7B 模型的内存压力；
- 原 [`../model_release/dataset.py`](../model_release/dataset.py:1) 的已知缺陷（未定义的 `temperature_token_id`、`datasetg` 路径笔误、缺特征即崩溃）。

## 运行步骤

```bash
cd /Users/mac/code/MultiPLY/AppleM2/patches

# 1) 生成最小假数据（8 条样本，每场景 6 个物体）
../.venv/bin/python make_fake_questions.py --out ../data/fake_questions.json --n 8 --scene_objs 6

# 2) 运行冒烟测试（mock 模型，跑 3 步）
../.venv/bin/python local_train.py --data ../data/fake_questions.json --steps 3
```

## 实测结果（已通过）

```
==> device: mps
==> mock model params: 4.89M
==> epoch 0
[step 0] loss=15.5096 loss1(lm)=10.6992 loss2(attn)=4.8104
[step 1] loss=11.6230 loss1(lm)=10.4046 loss2(attn)=1.2183
[step 2] loss=12.9764 loss1(lm)=10.4689 loss2(attn)=2.5075
✅ 本地冒烟测试完成：forward / 双损失 / backward 全部跑通
```

- ✅ 在 **MPS** 上跑通，loss 为有限值，双损失均参与计算。
- ✅ 特征投影、插入、注意力损失数据流逻辑正确。

## 命令行参数

[`local_train.py`](patches/local_train.py) 支持：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--data` | `../data/fake_questions.json` | 假数据路径 |
| `--epochs` | 1 | epoch 数 |
| `--steps` | 3 | 每 epoch 最多步数（冒烟测试用） |
| `--batch_size` | 2 | batch 大小 |
| `--device` | `auto` | `auto`/`cuda`/`mps`/`cpu`，便于对比验证 |

例如强制 CPU 复跑（排查 MPS 算子问题时有用）：
```bash
../.venv/bin/python local_train.py --device cpu --steps 3
```

## 踩坑记录

1. **`RecursionError: maximum recursion depth exceeded`**
   - 原因：mock 模型里写了 `self.model = self`（自引用别名），导致 `model.to(device)` 的 `_apply` 递归遍历子模块无限循环。
   - 解决：改用 `@property def model(self): return self`，避免注册为子模块。

2. **系统 torch `OMP: Error #15` + `Abort trap: 6`**
   - 原因：全局环境 OpenMP 库重复初始化。
   - 解决：改用独立 venv（见 [`01_env_setup.md`](01_env_setup.md)）。

3. **`transformers==4.31.0` 安装极慢/卡住**
   - 原因：arm64 上 `tokenizers`/旧版需源码构建。
   - 解决：本地冒烟测试不依赖 transformers，只装 `torch + easydict`。

## 本地能做 / 不能做的边界

| 能做（本地 M2） | 不能做（需云端 GPU） |
|----------------|---------------------|
| 验证训练循环逻辑 | 7B 全量训练 |
| 验证多感官特征插入 | FSDP 多卡分片 |
| 验证双损失计算与反向传播 | fp16 混合精度（MPS 支持不全） |
| 设备抽象 cuda/mps/cpu 切换 | 真实 feature_dict 采集（habitat-sim） |
| mock/小模型快速迭代 | 带音频的仿真（sound-spaces） |

## P4 · 真实模型多感官 token 注册验证（已通过）

除 mock 模型外，已用**真实 LLaMA 架构模型**（通过本地代理 `127.0.0.1:6984` 下载）验证了
[`../model_release/llava/llava/model/builder.py`](../model_release/llava/llava/model/builder.py:131) 的多感官 token 注册逻辑。

### 依赖安装（通过代理）
```bash
export http_proxy=http://127.0.0.1:6984 https_proxy=http://127.0.0.1:6984
uv pip install --python AppleM2/.venv/bin/python \
    "transformers==4.31.0" "tokenizers>=0.12.1,<0.14" "sentencepiece==0.1.99" \
    "accelerate==0.21.0" "huggingface_hub<0.18" protobuf orjson "einops==0.6.1" timm
```
实测：transformers 4.31.0 / tokenizers 0.13.3 / accelerate 0.21.0 / huggingface_hub 0.17.3。

### 运行
```bash
cd AppleM2/patches
export https_proxy=http://127.0.0.1:6984 http_proxy=http://127.0.0.1:6984
../.venv/bin/python verify_token_registration.py
# 默认模型：hf-internal-testing/tiny-random-LlamaForCausalLM（真实 LLaMA 架构，几 MB）
```

### 实测结果（全部通过）
```
注册前: vocab=32000, embedding_rows=32000
新增 token 数: 7
注册后: vocab=32007, embedding_rows=32007
[验证1] <scene>=32000 <visual>=32001 <tactile>=32002 <sound>=32003 <observe>=32004 <touch>=32005 <hit>=32006
[验证2] OK: embedding_rows(32007) == vocab(32007)
[验证3] <scene>/<tactile>/<sound>/<visual> 均切分为单 token ✓
[验证4] scene=6 tactile=1 sound=1 visual=1（插入位置数与期望一致）
[验证5] 特征写入 embedding (1,33,16) 的 6 个 scene 位置
✅ 真实模型多感官 token 注册验证全部通过
```

验证覆盖：**token 添加 / id 唯一连续 / embedding resize / 单 token 切分 / 位置定位 / 特征插入**，
与 [`../model_release/dataset.py`](../model_release/dataset.py:54) 的 token_id 提取、
[`../model_release/llava/llava/model/llava_arch.py`](../model_release/llava/llava/model/llava_arch.py:104) 的特征插入逻辑一致。

### 下载踩坑
- `JackFram/llama-68m` 的权重走 HF Xet CDN（`cas-bridge.xethub.hf.co`），经代理读超时；改用走普通 LFS 的 `hf-internal-testing/tiny-random-LlamaForCausalLM` 后秒下成功。
- `HF_ENDPOINT=hf-mirror.com` 与代理叠加会报 "missing commit header"，二者择一即可（本机用代理直连 huggingface.co）。

> 为何不用 7B：token 注册逻辑与模型尺寸无关，小模型即可完整验证；7B 留待云端。

## 下一步

- 进入云端阶段：把改造后的代码同步到云端 GPU，按 [`04_cloud_handoff.md`](04_cloud_handoff.md) 恢复 FSDP + fp16 + NCCL 跑全量训练。
- 真实 7B 对接：在云端用 [`../model_release/llava/llava/model/builder.py`](../model_release/llava/llava/model/builder.py:26) 加载 `liuhaotian/llava-v1.5-7b`，token 注册逻辑已在本地用真实小模型验证通过。
