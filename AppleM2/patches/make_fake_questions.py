"""
生成最小化的假问答数据（Apple M2 冒烟测试用）

目的：在没有真实 feature_dict / HM3D / Objaverse 数据的情况下，
构造若干条结构合法的样本，让本地训练脚本能跑通 forward/backward。

样本字段对齐 model_release/dataset.py 的读取逻辑：
- question / answer：文本，内嵌状态 token（<scene>/<tactile>/<sound>/<visual>）
- prediction：长度需与"场景物体特征数"一致的标签列表（0/1/-1）

注意：本地冒烟测试使用 LocalMultisensoryDataset（见 local_train.py），
它在缺少真实特征文件时用 torch.randn 占位，因此这里**不需要**真实 scene 目录。

用法：
    python make_fake_questions.py --out AppleM2/data/fake_questions.json --n 8 --scene_objs 6
"""

import argparse
import json
import os
import random


SCENE_TOKEN = "<scene>"
VISUAL_TOKEN = "<visual>"
TACTILE_TOKEN = "<tactile>"
SOUND_TOKEN = "<sound>"

QA_BANK = [
    ("Is the bed soft or hard?", "soft"),
    ("What is the material of the cup?", "ceramic"),
    ("Does the chair feel warm or cold?", "cold"),
    ("Is the pillow soft or hard?", "soft"),
    ("What sound does the object make when hit?", "metallic"),
    ("Is the surface smooth or rough?", "smooth"),
]


def make_one(scene_objs: int):
    q, a = random.choice(QA_BANK)
    # 在问题里嵌入若干状态 token，模拟多感官交互序列
    question = (
        f"{SCENE_TOKEN} You explore the room. "
        f"You touch it {TACTILE_TOKEN} and hit it {SOUND_TOKEN}. "
        f"You observe it {VISUAL_TOKEN}. {q}"
    )
    # prediction：场景中每个物体的监督标签
    #   1 = 答案相关物体；0 = 无关；-1 = 忽略
    prediction = [random.choice([0, 0, 1, -1]) for _ in range(scene_objs)]
    # 至少保证有一个正样本，避免注意力损失全 0
    if 1 not in prediction:
        prediction[random.randrange(scene_objs)] = 1

    return {
        "question": question,
        "answer": a,
        "prediction": prediction,
        # 不提供 scene/visual/tactile/sound 真实引用 -> 数据集会用 randn 占位
        "_scene_objs": scene_objs,  # 仅供本地数据集读取占位特征数量
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="AppleM2/data/fake_questions.json")
    parser.add_argument("--n", type=int, default=8, help="样本条数")
    parser.add_argument("--scene_objs", type=int, default=6, help="每个场景的物体特征数")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    items = [make_one(args.scene_objs) for _ in range(args.n)]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    print(f"wrote {len(items)} fake samples -> {args.out}")
    print("sample[0]:")
    print(json.dumps(items[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
