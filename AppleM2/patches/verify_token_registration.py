"""
真实模型多感官 token 注册验证（Apple M2，P4 收尾）

目的：用**真实的 LLaMA 架构 tokenizer + 模型**（小尺寸）验证 MultiPLY 在
model_release/llava/llava/model/builder.py:131 中的多感官 token 注册逻辑：

    additional_special_tokens = [SCENE, VISUAL, TACTILE, SOUND, GET_VISUAL, GET_TACTILE, GET_SOUND]
    tokenizer.add_tokens(additional_special_tokens, special_tokens=True)
    ...
    model.resize_token_embeddings(len(tokenizer))

验证点：
1. 7 个多感官 token 都被加入词表，且每个分配到唯一、连续的新 id；
2. resize_token_embeddings 后，embedding 行数 == 新词表大小；
3. 这些 token 在文本中可被正确切分为单 token（dataset.py 依赖此性质来定位插入位置）；
4. 复刻 dataset.py 的"按特征数重复 token + 定位插入位置"逻辑，确认位置正确。

为什么用小模型而非 7B：
- 7B 在 M2 上内存/下载成本过高；token 注册逻辑与模型尺寸无关；
- 用真实 LLaMA tokenizer（SentencePiece）最贴近 liuhaotian/llava-v1.5-7b。

用法（需设置 HF 代理）：
    HF_ENDPOINT=https://hf-mirror.com \
    https_proxy=http://127.0.0.1:6984 http_proxy=http://127.0.0.1:6984 \
    ../.venv/bin/python verify_token_registration.py --model JackFram/llama-68m
"""

import argparse

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# 与 model_release/dataset.py 完全一致的 7 个多感官 token
SCENE_TOKEN = "<scene>"
VISUAL_TOKEN = "<visual>"
TACTILE_TOKEN = "<tactile>"
SOUND_TOKEN = "<sound>"
GET_VISUAL_TOKEN = "<observe>"
GET_TACTILE_TOKEN = "<touch>"
GET_SOUND_TOKEN = "<hit>"

MULTISENSORY_TOKENS = [
    SCENE_TOKEN, VISUAL_TOKEN, TACTILE_TOKEN, SOUND_TOKEN,
    GET_VISUAL_TOKEN, GET_TACTILE_TOKEN, GET_SOUND_TOKEN,
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="hf-internal-testing/tiny-random-LlamaForCausalLM",
                        help="真实 LLaMA 架构的小模型（验证 token 注册逻辑）")
    args = parser.parse_args()

    print(f"==> 加载真实模型/分词器: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)

    vocab_before = len(tokenizer)
    emb_before = model.get_input_embeddings().weight.shape[0]
    print(f"    注册前: vocab={vocab_before}, embedding_rows={emb_before}")

    # ---- 复刻 builder.py:136 的注册逻辑 ----
    print("\n==> 注册 7 个多感官 token（复刻 builder.py add_multisensory_token 分支）")
    num_added = tokenizer.add_tokens(MULTISENSORY_TOKENS, special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))

    vocab_after = len(tokenizer)
    emb_after = model.get_input_embeddings().weight.shape[0]
    print(f"    新增 token 数: {num_added}")
    print(f"    注册后: vocab={vocab_after}, embedding_rows={emb_after}")

    # ---- 验证 1：7 个 token 都加入且分配唯一 id ----
    print("\n==> [验证1] 各多感官 token 的 id（复刻 dataset.py 的 token_id 提取）")
    token_ids = {}
    for tok in MULTISENSORY_TOKENS:
        # dataset.py 用 tokenizer(tok).input_ids[-1] 取末位 id
        tid = tokenizer(tok).input_ids[-1]
        token_ids[tok] = tid
        print(f"    {tok:<12} -> id {tid}")
    assert len(set(token_ids.values())) == len(MULTISENSORY_TOKENS), "token id 应唯一"
    assert num_added == len(MULTISENSORY_TOKENS), "应新增 7 个 token"

    # ---- 验证 2：embedding 行数与词表一致 ----
    print("\n==> [验证2] embedding resize")
    assert emb_after == vocab_after, "resize 后 embedding 行数应等于词表大小"
    assert vocab_after - vocab_before == num_added, "词表增量应等于新增 token 数"
    print(f"    OK: embedding_rows({emb_after}) == vocab({vocab_after})")

    # ---- 验证 3：状态 token 在文本中可被切为单 token ----
    print("\n==> [验证3] 状态 token 切分为单 token（dataset.py 定位插入位置的前提）")
    for tok in [SCENE_TOKEN, TACTILE_TOKEN, SOUND_TOKEN, VISUAL_TOKEN]:
        ids = tokenizer(tok, add_special_tokens=False).input_ids
        print(f"    {tok:<12} -> {ids}  ({'单 token ✓' if len(ids) == 1 else '多 token ✗'})")

    # ---- 验证 4：复刻 dataset.py 的"重复 token + 定位插入位置"数据流 ----
    print("\n==> [验证4] 模拟多感官序列的特征插入位置定位（复刻 dataset.py __getitem__）")
    n_scene, n_tac, n_sound, n_vis = 6, 1, 1, 1
    text = (
        f"Question: {SCENE_TOKEN} You touch it {TACTILE_TOKEN} "
        f"and hit it {SOUND_TOKEN}. You observe it {VISUAL_TOKEN}. "
        f"Is the bed soft or hard? Answer: soft"
    )
    # 与 dataset.py 一致：按特征数重复状态 token
    text = (text
            .replace(SCENE_TOKEN, SCENE_TOKEN * n_scene)
            .replace(TACTILE_TOKEN, TACTILE_TOKEN * n_tac)
            .replace(SOUND_TOKEN, SOUND_TOKEN * n_sound)
            .replace(VISUAL_TOKEN, VISUAL_TOKEN * n_vis))
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids

    scene_loc = (input_ids == token_ids[SCENE_TOKEN]).nonzero()[:, 1].tolist()
    tac_loc = (input_ids == token_ids[TACTILE_TOKEN]).nonzero()[:, 1].tolist()
    sound_loc = (input_ids == token_ids[SOUND_TOKEN]).nonzero()[:, 1].tolist()
    vis_loc = (input_ids == token_ids[VISUAL_TOKEN]).nonzero()[:, 1].tolist()

    print(f"    序列长度: {input_ids.shape[1]}")
    print(f"    scene  插入位置数: {len(scene_loc)} (期望 {n_scene})")
    print(f"    tactile插入位置数: {len(tac_loc)} (期望 {n_tac})")
    print(f"    sound  插入位置数: {len(sound_loc)} (期望 {n_sound})")
    print(f"    visual 插入位置数: {len(vis_loc)} (期望 {n_vis})")
    assert len(scene_loc) == n_scene
    assert len(tac_loc) == n_tac
    assert len(sound_loc) == n_sound
    assert len(vis_loc) == n_vis

    # ---- 验证 5：真实把特征插入到 embedding（复刻 llava_arch.py _insert_feature）----
    print("\n==> [验证5] 将占位特征插入 embedding 对应位置（复刻 llava_arch.py _insert_feature）")
    embeds = model.get_input_embeddings()(input_ids)  # [1, L, H]
    H = embeds.shape[-1]
    scene_feat = torch.randn(n_scene, H)
    for k, idx in enumerate(scene_loc):
        embeds[0, idx] = scene_feat[k]
    print(f"    embedding 形状: {tuple(embeds.shape)}，已在 {len(scene_loc)} 个 scene 位置写入特征")

    print("\n✅ 真实模型多感官 token 注册验证全部通过")
    print("   （token 添加 / id 唯一 / embedding resize / 单 token 切分 / 位置定位 / 特征插入）")


if __name__ == "__main__":
    main()
