"""
fsdp_train_m2.py —— 原 model_release/fsdp_train.py 的 Apple M2 适配版

相对原版的改动（文件名加 _m2 以区分）：
1. 去掉 CUDA 硬编码：所有 .to("cuda") -> .to(DEVICE)，DEVICE 由 device_utils.get_device() 决定；
2. 去掉 FSDP / NCCL / fp16 MixedPrecision：单机 fp32（MPS 对 fp16/autocast 支持不全）；
3. torch.cuda.* 调用改为 device_utils.empty_cache(DEVICE) 等设备无关封装；
4. 数据集换用 dataset_m2.MultisensoryDatasetM2（修复了原 dataset.py 的缺陷）；
5. 模型支持两种：
   - --mock（默认）：MockMultiplyModel，验证训练逻辑，无需下载 7B；
   - --model <path>：通过 llava builder 加载真实模型（云端/有权重时用）。

设计原则：与原 fsdp_train.py 的双损失逻辑（loss1 语言建模 + loss2 物体选择注意力）
保持一致，仅替换设备/并行/精度相关部分。

用法：
    # mock 模型 + 假数据冒烟测试
    python fsdp_train_m2.py --data ../../data/fake_questions.json --mock --steps 3

    # 真实模型（需 transformers + 权重；7B 建议云端）
    python fsdp_train_m2.py --data <real.json> --model liuhaotian/llava-v1.5-7b
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict
from torch.utils.data import DataLoader

from device_utils import get_device, empty_cache
from dataset_m2 import MultisensoryDatasetM2

ANSWER_TOKEN_ID = 22550
FEAT_DIM = 1024
HIDDEN = 64
VOCAB = 32007  # 32000 基础词表 + 7 个多感官 token


# =====================================================================
# 微型 mock 模型（与 patches/local_train.py 一致，复刻 llava_arch 数据流）
# =====================================================================
class MockMultiplyModel(nn.Module):
    def __init__(self, hidden=HIDDEN, vocab=VOCAB, feat_dim=FEAT_DIM):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.mm_projector = nn.Linear(feat_dim, hidden)
        self.tactile_projector = nn.Linear(feat_dim, hidden)
        self.sound_projector = nn.Linear(feat_dim, hidden)
        layer = nn.TransformerEncoderLayer(hidden, nhead=4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.lm_head = nn.Linear(hidden, vocab)

    @property
    def model(self):
        return self

    def _insert(self, embeds, feat, locs):
        for (bi, idx), f in zip(locs, feat):
            embeds[bi, idx] = f
        return embeds

    def forward(self, input_ids, attention_mask, labels, feature_dict, output_hidden_states=True):
        fd = EasyDict(feature_dict)
        embeds = self.embed(input_ids)
        scene_proj = self.mm_projector(fd.scene_feature)
        visual_proj = self.mm_projector(fd.visual_feature)
        tactile_proj = self.tactile_projector(fd.tactile_feature)
        sound_proj = self.sound_projector(fd.sound_feature)

        for bi, start in fd.scene_insert_loc:
            s = scene_proj[bi]
            n = min(s.shape[0], embeds.shape[1] - start)
            embeds[bi, start:start + n] = s[:n]
        embeds = self._insert(embeds, visual_proj, fd.visual_insert_loc)
        embeds = self._insert(embeds, tactile_proj, fd.tactile_insert_loc)
        embeds = self._insert(embeds, sound_proj, fd.sound_insert_loc)

        hidden = self.encoder(embeds, src_key_padding_mask=(attention_mask == 0))
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1),
                                   ignore_index=-100)
        return EasyDict(loss=loss, logits=logits, hidden_states=[hidden])


# =====================================================================
# 训练一个 epoch（复刻原 fsdp_train.py:80 的双损失逻辑，设备无关）
# =====================================================================
def train_one_epoch(dataloader, optimizer, model, device, max_steps=None):
    model.train()
    for step, sample in enumerate(dataloader):
        if max_steps is not None and step >= max_steps:
            break
        feature_dict = EasyDict(
            scene_feature=sample.scene_feature.to(device),
            visual_feature=sample.visual_feature.to(device),
            tactile_feature=sample.tactile_feature.to(device),
            sound_feature=sample.sound_feature.to(device),
            scene_insert_loc=sample.scene_insert_loc,
            visual_insert_loc=sample.visual_insert_loc,
            tactile_insert_loc=sample.tactile_insert_loc,
            sound_insert_loc=sample.sound_insert_loc,
        )
        input_ids = sample.input_ids.to(device)
        attention_mask = sample.attention_mask.to(device)

        labels = input_ids.clone()
        for bi in range(labels.shape[0]):
            row = (labels[bi] == ANSWER_TOKEN_ID).nonzero()
            if row.numel() > 0:
                labels[bi, : row[0].item() + 2] = -100
        labels[input_ids == 0] = -100

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                        labels=labels, feature_dict=feature_dict, output_hidden_states=True)
        loss1 = outputs.loss

        # loss2：物体选择注意力损失
        hidden_state = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
        scene_feature = model.model.mm_projector(sample.scene_feature.to(device))
        attention = torch.einsum("abf,acf->abc", scene_feature, hidden_state).squeeze(-1)
        prediction = sample.prediction.to(device)
        weights = torch.zeros_like(attention)
        weights[prediction == 0] = 0.2
        weights[prediction == 1] = 1.0
        for i in range(prediction.shape[0]):
            weights[i][sample.max_scene_length[i]:] = 0
        attention_flat = attention.reshape(-1)
        prediction_flat = prediction.reshape(-1).clamp(min=0)
        weights_flat = weights.reshape(-1)
        pos_weight = (torch.ones(attention_flat.shape) * 5).to(device)
        loss2 = F.binary_cross_entropy_with_logits(
            attention_flat, prediction_flat, weight=weights_flat, pos_weight=pos_weight)

        loss = loss1 + loss2
        loss.backward()
        optimizer.step()
        print(f"[step {step}] loss={loss.item():.4f} loss1={loss1.item():.4f} loss2={loss2.item():.4f}")
    empty_cache(device)


# 多感官 token（与 dataset_m2 / builder.py 一致）
MULTISENSORY_TOKENS = [
    "<scene>", "<visual>", "<tactile>", "<sound>", "<temperature>",
    "<observe>", "<touch>", "<hit>",
]


def build_model(args, device):
    if args.mock or not args.model:
        print("==> 使用 MockMultiplyModel（逻辑验证，无需下载 7B 权重）")
        # mock 模式仍用一个真实的轻量 tokenizer，以驱动 dataset_m2 的真实数据流
        from transformers import AutoTokenizer
        print(f"    加载轻量 tokenizer: {args.tokenizer}")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=False)
        tokenizer.add_tokens(MULTISENSORY_TOKENS, special_tokens=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = MockMultiplyModel(vocab=len(tokenizer)).to(device)
        return model, tokenizer
    # 真实模型分支（需要 transformers + llava + 权重）
    print(f"==> 加载真实模型: {args.model}")
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path
    model_name = get_model_name_from_path(args.model)
    tokenizer, model, _, _ = load_pretrained_model(
        args.model, None, model_name, device_map=None, add_multisensory_token=True)
    del model.model.vision_tower
    return model.to(device), tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../../data/fake_questions.json")
    parser.add_argument("--model", default="", help="真实模型路径；留空或 --mock 用 mock 模型")
    parser.add_argument("--mock", action="store_true", help="强制使用 mock 模型")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--tokenizer", default="hf-internal-testing/tiny-random-LlamaForCausalLM",
                        help="mock 模式下驱动 dataset_m2 的轻量真实 tokenizer")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"==> device: {device}")
    assert os.path.exists(args.data), f"找不到数据 {args.data}，请先用 make_fake_questions.py 生成"

    model, tokenizer = build_model(args, device)

    dataset = MultisensoryDatasetM2(args.data, tokenizer, args.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                            collate_fn=dataset.collate_wrapper)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6)
    for epoch in range(args.epochs):
        print(f"==> epoch {epoch}")
        train_one_epoch(dataloader, optimizer, model, device, max_steps=args.steps)
    print("✅ fsdp_train_m2 训练流程跑通")


if __name__ == "__main__":
    main()
