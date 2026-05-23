"""
本地训练脚本（Apple M2 冒烟测试 / 逻辑 debug 版）

这是 model_release/fsdp_train.py 的本地化改写，遵循 AppleM2/Plan.md 的 P1-P4：
- 去掉 CUDA 硬编码，改用 device_utils.get_device()（cuda/mps/cpu 三态）
- 去掉 FSDP / NCCL / fp16 混合精度，单机 fp32
- 内联一个简化版数据集 LocalMultisensoryDataset，规避原 dataset.py 的已知缺陷
  （未定义的 temperature_token_id、datasetg 路径笔误、缺特征即崩溃等）
- 默认使用 MockMultiplyModel（微型模型）验证训练循环 + 多感官特征插入 + 双损失逻辑，
  无需下载 7B 权重，几秒内跑通一个 step。

目标：在 M2 上验证"数据流 / 特征插入 / 双损失 / 反向传播"的逻辑正确性，
而非真正训练。真正训练在云端用 fsdp_train.py。

用法：
    # 1) 先生成假数据
    python make_fake_questions.py --out ../data/fake_questions.json --n 8 --scene_objs 6
    # 2) 跑冒烟测试（mock 模型，1 个 epoch）
    python local_train.py --data ../data/fake_questions.json --steps 3
"""

import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from easydict import EasyDict

from device_utils import get_device, empty_cache


# ---- 多感官 token（与 model_release/dataset.py 对齐）----
SCENE_TOKEN = "<scene>"
VISUAL_TOKEN = "<visual>"
TACTILE_TOKEN = "<tactile>"
SOUND_TOKEN = "<sound>"

HIDDEN = 64          # mock 模型隐藏维度（远小于 7B 的 4096，便于本地跑）
FEAT_DIM = 1024      # 与真实特征维度一致（scene/visual=1024）
VOCAB = 32000        # 近似 LLaMA 词表
ANSWER_TOKEN_ID = 22550   # 原 fsdp_train.py 用 22550 定位 "Answer" 起点


# =====================================================================
# 简化版数据集：缺特征即用 randn 占位，规避原 dataset.py 的崩溃点
# =====================================================================
class LocalMultisensoryDataset(Dataset):
    def __init__(self, json_path, max_length=256):
        with open(json_path) as f:
            self.items = json.load(f)
        self.max_length = max_length

    def __len__(self):
        return len(self.items)

    def _fake_tokenize(self, text, n_scene, n_tac, n_sound, n_vis):
        """把文本粗略转成 token id 序列，并记录各模态特征插入位置。

        这里不依赖真实 tokenizer（冒烟测试不关心语义），
        用占位 token + 在序列中预留 token 槽位来模拟 dataset.py 的插入机制。
        """
        ids = []
        scene_loc, tac_loc, sound_loc, vis_loc = [], [], [], []

        # [问题前缀]
        ids += [1, 100, 101]  # bos + 几个普通 token

        # <scene> * n_scene
        for _ in range(n_scene):
            scene_loc.append(len(ids)); ids.append(200)
        # <tactile> * n_tac
        for _ in range(n_tac):
            tac_loc.append(len(ids)); ids.append(201)
        # <sound> * n_sound
        for _ in range(n_sound):
            sound_loc.append(len(ids)); ids.append(202)
        # <visual> * n_vis
        for _ in range(n_vis):
            vis_loc.append(len(ids)); ids.append(203)

        # "Answer:" 标记 + 答案 token
        ids += [102, 103]
        ids.append(ANSWER_TOKEN_ID)   # 答案起点定位 token
        ids += [300, 301]             # 答案内容

        # padding 到 max_length
        attn = [1] * len(ids)
        while len(ids) < self.max_length:
            ids.append(0); attn.append(0)
        ids = ids[: self.max_length]
        attn = attn[: self.max_length]

        return (
            torch.tensor(ids).unsqueeze(0),
            torch.tensor(attn).unsqueeze(0),
            scene_loc, tac_loc, sound_loc, vis_loc,
        )

    def __getitem__(self, idx):
        item = self.items[idx]
        n_scene = int(item.get("_scene_objs", 6))
        n_tac, n_sound, n_vis = 1, 1, 1

        input_ids, attn, scene_loc, tac_loc, sound_loc, vis_loc = self._fake_tokenize(
            item["question"], n_scene, n_tac, n_sound, n_vis
        )

        # 占位特征（真实环境来自 feature_dict/*.pt）
        scene_feature = torch.randn(n_scene, FEAT_DIM)
        visual_feature = torch.randn(n_vis, FEAT_DIM)
        tactile_feature = torch.randn(n_tac, FEAT_DIM)
        sound_feature = torch.randn(n_sound, FEAT_DIM)

        prediction = torch.tensor(item["prediction"]).float()
        prediction[prediction > 0] = 1  # 与 fsdp_train.py 一致：>0 视为正样本

        return EasyDict(
            input_ids=input_ids,
            attention_mask=attn,
            length=int(attn.sum().item()),
            scene_feature=scene_feature,
            visual_feature=visual_feature,
            tactile_feature=tactile_feature,
            sound_feature=sound_feature,
            scene_insert_loc=scene_loc,
            visual_insert_loc=vis_loc,
            tactile_insert_loc=tac_loc,
            sound_insert_loc=sound_loc,
            prediction=prediction,
        )

    def collate(self, batch):
        max_len = max(b.length for b in batch)
        max_scene = max(b.scene_feature.shape[0] for b in batch)

        scene_feature = torch.zeros(len(batch), max_scene, FEAT_DIM)
        prediction = torch.zeros(len(batch), max_scene)
        for j, b in enumerate(batch):
            scene_feature[j, : b.scene_feature.shape[0]] = b.scene_feature
            prediction[j, : b.scene_feature.shape[0]] = b.prediction

        def cat(key):
            return torch.cat([getattr(b, key) for b in batch])

        def locs(key):
            out = []
            for bi, b in enumerate(batch):
                out += [[bi, x] for x in getattr(b, key)]
            return out

        return EasyDict(
            input_ids=torch.cat([b.input_ids for b in batch])[..., :max_len],
            attention_mask=torch.cat([b.attention_mask for b in batch])[..., :max_len],
            scene_feature=scene_feature,
            visual_feature=cat("visual_feature"),
            tactile_feature=cat("tactile_feature"),
            sound_feature=cat("sound_feature"),
            scene_insert_loc=locs("scene_insert_loc"),
            visual_insert_loc=locs("visual_insert_loc"),
            tactile_insert_loc=locs("tactile_insert_loc"),
            sound_insert_loc=locs("sound_insert_loc"),
            prediction=prediction,
            max_scene_length=torch.tensor([b.scene_feature.shape[0] for b in batch]),
        )


# =====================================================================
# 微型 mock 模型：复刻 LLaVA 多感官架构的关键数据流（特征投影 + 插入 + 双输出）
# =====================================================================
class MockMultiplyModel(nn.Module):
    """模拟 llava_arch.py 的核心逻辑：

    - 各模态投影器把 1024 维特征映射到 hidden
    - 把投影特征插入到 token embedding 的对应位置
    - 一个小 Transformer 编码 + lm_head 出语言建模 logits
    - 暴露 mm_projector 供训练脚本计算物体选择注意力损失（loss2）
    """

    def __init__(self, hidden=HIDDEN, vocab=VOCAB, feat_dim=FEAT_DIM):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.mm_projector = nn.Linear(feat_dim, hidden)        # scene/visual
        self.tactile_projector = nn.Linear(feat_dim, hidden)
        self.sound_projector = nn.Linear(feat_dim, hidden)
        layer = nn.TransformerEncoderLayer(hidden, nhead=4, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.lm_head = nn.Linear(hidden, vocab)

    @property
    def model(self):
        # 让训练脚本能用 model.model.mm_projector 风格访问（对齐真实 LLaVA 结构）。
        # 用 property 返回 self，避免注册成子模块导致 .to() 递归。
        return self

    def _insert(self, embeds, feat, locs):
        for (bi, idx), f in zip(locs, feat):
            embeds[bi, idx] = f
        return embeds

    def forward(self, input_ids, attention_mask, labels, feature_dict, output_hidden_states=True):
        fd = EasyDict(feature_dict)
        embeds = self.embed(input_ids)

        scene_proj = self.mm_projector(fd.scene_feature)      # [B, S, H]
        visual_proj = self.mm_projector(fd.visual_feature)    # [N, H]
        tactile_proj = self.tactile_projector(fd.tactile_feature)
        sound_proj = self.sound_projector(fd.sound_feature)

        # scene 特征逐 batch 插入（scene_insert_loc 只标一个起点，按序铺开）
        # 这里简化为：把每个 batch 的 scene 起点之后铺 S 个 scene 特征
        for bi, start in fd.scene_insert_loc:
            s = scene_proj[bi]
            n = min(s.shape[0], embeds.shape[1] - start)
            embeds[bi, start:start + n] = s[:n]

        embeds = self._insert(embeds, visual_proj, fd.visual_insert_loc)
        embeds = self._insert(embeds, tactile_proj, fd.tactile_insert_loc)
        embeds = self._insert(embeds, sound_proj, fd.sound_insert_loc)

        pad_mask = (attention_mask == 0)
        hidden = self.encoder(embeds, src_key_padding_mask=pad_mask)
        logits = self.lm_head(hidden)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        return EasyDict(loss=loss, logits=logits, hidden_states=[hidden])


# =====================================================================
# 训练一个 epoch（复刻 fsdp_train.py 的双损失逻辑）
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

        # ---- label 处理：仅对 "Answer:" 之后计算语言建模损失 ----
        labels = input_ids.clone()
        answer_positions = torch.where(labels == ANSWER_TOKEN_ID)
        # 每个 batch 行找到答案起点，之前的 label 置 -100
        for bi in range(labels.shape[0]):
            row = (labels[bi] == ANSWER_TOKEN_ID).nonzero()
            if row.numel() > 0:
                ans = row[0].item()
                labels[bi, : ans + 1] = -100
        labels[input_ids == 0] = -100  # padding 忽略

        optimizer.zero_grad()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            feature_dict=feature_dict,
            output_hidden_states=True,
        )

        # ---- loss1：语言建模 ----
        loss1 = outputs.loss

        # ---- loss2：物体选择注意力损失（复刻 fsdp_train.py 111-129）----
        hidden_state = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)   # [B,1,H]
        scene_feature = model.model.mm_projector(sample.scene_feature.to(device))  # [B,S,H]
        attention = torch.einsum("abf,acf->abc", scene_feature, hidden_state).squeeze(-1)  # [B,S]

        prediction = sample.prediction.to(device)
        weights = torch.zeros_like(attention)
        weights[prediction == 0] = 0.2
        weights[prediction == 1] = 1.0
        weights[prediction == -1] = 0.0
        for i in range(prediction.shape[0]):
            weights[i][sample.max_scene_length[i]:] = 0

        attention_flat = attention.reshape(-1)
        prediction_flat = prediction.reshape(-1).clamp(min=0)  # -1 -> 0（已被 weight 屏蔽）
        weights_flat = weights.reshape(-1)
        pos_weight = (torch.ones(attention_flat.shape) * 5).to(device)

        loss2 = F.binary_cross_entropy_with_logits(
            attention_flat, prediction_flat, weight=weights_flat, pos_weight=pos_weight
        )

        loss = loss1 + loss2
        loss.backward()
        optimizer.step()

        print(
            f"[step {step}] loss={loss.item():.4f} "
            f"loss1(lm)={loss1.item():.4f} loss2(attn)={loss2.item():.4f}"
        )

    empty_cache(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/fake_questions.json")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3, help="每个 epoch 最多跑几步（冒烟测试）")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--device", default="auto", help="auto/cuda/mps/cpu")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"==> device: {device}")

    if not os.path.exists(args.data):
        raise FileNotFoundError(
            f"找不到 {args.data}，请先运行 make_fake_questions.py 生成假数据"
        )

    dataset = LocalMultisensoryDataset(args.data)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate
    )

    model = MockMultiplyModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"==> mock model params: {n_params/1e6:.2f}M")

    for epoch in range(args.epochs):
        print(f"==> epoch {epoch}")
        train_one_epoch(dataloader, optimizer, model, device, max_steps=args.steps)

    print("✅ 本地冒烟测试完成：forward / 双损失 / backward 全部跑通")


if __name__ == "__main__":
    main()
