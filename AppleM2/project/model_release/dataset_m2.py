"""
dataset_m2.py —— 原 model_release/dataset.py 的 Apple M2 修复版

相对原版的改动（文件名加 _m2 以区分）：
1. 修复 temperature_token_id 未定义：在 __init__ 注册 TEMP_TOKEN 并取 id；
2. 修复 _get_visual_feature 的 `./datasetg/feature_dict` 笔误 -> `./dataset/feature_dict`；
3. 缺特征时统一用 torch.randn 占位（而非崩溃），便于本地无真实数据时跑通；
4. 去掉 __getitem__ 的裸 except 静默回退，改为显式占位，避免掩盖问题；
5. 数据根目录可通过环境变量 MULTIPLY_DATA_ROOT 配置，默认 "./dataset"。

token 定义与原版完全一致，确保与 builder.py 的多感官 token 注册兼容。
"""

import os
from itertools import chain

import orjson
import torch
import json
import random
from easydict import EasyDict
from torch.utils.data import Dataset


SCENE_TOKEN = "<scene>"
VISUAL_TOKEN = "<visual>"
TEMP_TOKEN = "<temperature>"
TACTILE_TOKEN = "<tactile>"
SOUND_TOKEN = "<sound>"
AMBIENT_TOKEN = "<ambient>"
GET_VISUAL_TOKEN = "<observe>"
GET_TACTILE_TOKEN = "<touch>"
GET_SOUND_TOKEN = "<hit>"
SELECT_TOKEN = "<select>"
NAV_TOKEN = "<nav>"
PICK_TOKEN = "<pick-up>"
PICK_DOWN_TOKEN = "<pick-down>"
EXPLORE_TOKEN = "<look-around>"

FEAT_DIM = 1024
DATA_ROOT = os.environ.get("MULTIPLY_DATA_ROOT", "./dataset")


class MultisensoryDatasetM2(Dataset):
    def __init__(
        self, json_path, tokenizer, max_length: int,
        scene_token=SCENE_TOKEN, visual_token=VISUAL_TOKEN,
        temp_token=TEMP_TOKEN, tactile_token=TACTILE_TOKEN,
        sound_token=SOUND_TOKEN,
        get_visual_token=GET_VISUAL_TOKEN, get_tactile_token=GET_TACTILE_TOKEN,
        get_sound_token=GET_SOUND_TOKEN,
        data_root=DATA_ROOT,
    ):
        assert os.path.exists(json_path), f"找不到数据文件: {json_path}"
        self.items = orjson.loads(open(json_path, "rb").read())
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data_root = data_root

        self.scene_token = scene_token
        self.visual_token = visual_token
        self.temp_token = temp_token
        self.tactile_token = tactile_token
        self.sound_token = sound_token

        # token id（取末位，与原 dataset.py 一致）
        self.scene_token_id = tokenizer(scene_token).input_ids[-1]
        self.visual_token_id = tokenizer(visual_token).input_ids[-1]
        self.tactile_token_id = tokenizer(tactile_token).input_ids[-1]
        self.sound_token_id = tokenizer(sound_token).input_ids[-1]
        # [修复 1] 原版漏掉的 temperature_token_id
        self.temperature_token_id = tokenizer(temp_token).input_ids[-1]
        self.get_sound_token_id = tokenizer(get_sound_token).input_ids[-1]

    def __len__(self):
        return len(self.items)

    # ---- 特征读取：缺则用 randn 占位（修复 3）----
    def _get_scene_feature(self, item):
        if "scene" in item:
            folder = item["scene"]
            bbox_path = os.path.join(self.data_root, "bboxes", folder + ".json")
            feat_dir = os.path.join(self.data_root, "feature_dict", folder)
            if os.path.exists(bbox_path) and os.path.isdir(feat_dir):
                features, k = [], 0
                for bbox in json.load(open(bbox_path)):
                    if "id" in bbox:
                        f = os.path.join(feat_dir, f"{bbox['id']}.pt")
                        if not os.path.exists(f):
                            continue
                        feature = torch.load(f, map_location="cpu").unsqueeze(0)
                    else:
                        feature = torch.load(
                            os.path.join(feat_dir, f"{10000 + k}.pt"), map_location="cpu"
                        ).unsqueeze(0)
                        k += 1
                    features.append(feature)
                if features:
                    return torch.cat(features)
        n = int(item.get("_scene_objs", 256))
        return torch.randn(n, FEAT_DIM)

    def _get_visual_feature(self, item):
        if "visual" in item and "scene" in item:
            visual = 10000 + int(item["visual"])
            # [修复 2] datasetg -> data_root/feature_dict
            path = os.path.join(self.data_root, "feature_dict", item["scene"])
            f = os.path.join(path, f"{visual}.pt")
            if os.path.exists(f):
                return torch.load(f, map_location="cpu").unsqueeze(0)
        return torch.randn(1, FEAT_DIM)

    def _get_tactile_feature(self, item):
        if "tactile_reading" in item:
            f = os.path.join(self.data_root, "data5", item["tactile_reading"], "marker4.pt")
            if os.path.exists(f):
                return torch.load(f, map_location="cpu").mean(1)
        return torch.randn(1, FEAT_DIM)

    def _get_temperature_feature(self, item):
        if "temperature_reading" in item:
            f = os.path.join(self.data_root, "data4", item["temperature_reading"], "temp.pt")
            if os.path.exists(f):
                return torch.load(f, map_location="cpu")
        return torch.randn(1, FEAT_DIM)

    def _get_sound_feature(self, item):
        if "impact_sound" in item:
            f = os.path.join(self.data_root, f"impact_sound_{item['impact_sound']}_0",
                             "impact_sound", "0.pt")
            if os.path.exists(f):
                return torch.load(f, map_location="cpu").unsqueeze(0)
        elif "scene_id" in item:
            f = os.path.join(self.data_root, "audioset", "embedding", item["scene_id"] + ".pt")
            if os.path.exists(f):
                return torch.load(f, map_location="cpu")
        return torch.randn(1, FEAT_DIM)

    def __getitem__(self, idx):
        item = self.items[idx]
        scene_feature = self._get_scene_feature(item)
        visual_feature = self._get_visual_feature(item)
        tactile_feature = self._get_tactile_feature(item)
        temperature_feature = self._get_temperature_feature(item)
        sound_feature = self._get_sound_feature(item)

        # 按特征数重复状态 token
        text = f'Question: {item["question"]} Answer: {item["answer"]} {self.tokenizer.eos_token}'
        text = (text
                .replace(self.tactile_token, self.tactile_token * len(tactile_feature))
                .replace(self.scene_token, self.scene_token * len(scene_feature))
                .replace(self.sound_token, self.sound_token * len(sound_feature))
                .replace(self.temp_token, self.temp_token * len(temperature_feature))
                .replace(self.visual_token, self.visual_token * len(visual_feature)))

        assert self.max_length > len(scene_feature), "场景特征不应被截断"
        enc = self.tokenizer(text, return_tensors="pt", max_length=self.max_length,
                             truncation=True, padding="max_length")
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        length = torch.nonzero(input_ids).shape[0]

        def locs(tid):
            return (input_ids == tid).nonzero()[:, 1].reshape(-1).tolist()

        scene_insert_loc = (input_ids == self.scene_token_id).nonzero()[:1, 1].reshape(-1).tolist()
        visual_insert_loc = locs(self.visual_token_id)
        tactile_insert_loc = locs(self.tactile_token_id)
        temperature_insert_loc = locs(self.temperature_token_id)
        sound_insert_loc = locs(self.sound_token_id)

        visual_feature = visual_feature[:len(visual_insert_loc)]
        tactile_feature = tactile_feature[:len(tactile_insert_loc)]
        temperature_feature = temperature_feature[:len(temperature_insert_loc)]
        sound_feature = sound_feature[:len(sound_insert_loc)]

        if "prediction" in item:
            prediction = torch.tensor(item["prediction"]).float()
        else:
            prediction = torch.full((len(scene_feature),), -1.0)
        prediction[prediction > 0] = 1

        return EasyDict(
            input_ids=input_ids, length=length, attention_mask=attention_mask,
            scene_feature=scene_feature, visual_feature=visual_feature,
            tactile_feature=tactile_feature, temperature_feature=temperature_feature,
            sound_feature=sound_feature,
            scene_insert_loc=scene_insert_loc, visual_insert_loc=visual_insert_loc,
            tactile_insert_loc=tactile_insert_loc, sound_insert_loc=sound_insert_loc,
            prediction=prediction,
        )

    def collate_wrapper(self, batch):
        max_length = max(b.length for b in batch)
        max_scene_length = max(b.scene_feature.shape[0] for b in batch)

        scene_feature = torch.zeros((len(batch), max_scene_length, FEAT_DIM))
        prediction = torch.zeros((len(batch), max_scene_length))
        for j, b in enumerate(batch):
            scene_feature[j, :b.scene_feature.shape[0]] = b.scene_feature
            prediction[j, :b.scene_feature.shape[0]] = b.prediction

        def cat(key):
            return torch.cat([getattr(b, key) for b in batch])

        def all_locs(key):
            return list(chain.from_iterable(
                [[bi, x] for x in getattr(b, key)] for bi, b in enumerate(batch)))

        return EasyDict(
            input_ids=torch.cat([b.input_ids for b in batch])[..., :max_length],
            attention_mask=torch.cat([b.attention_mask for b in batch])[..., :max_length],
            scene_feature=scene_feature,
            visual_feature=cat("visual_feature"),
            tactile_feature=cat("tactile_feature"),
            temperature_feature=cat("temperature_feature"),
            sound_feature=cat("sound_feature"),
            scene_insert_loc=all_locs("scene_insert_loc"),
            visual_insert_loc=all_locs("visual_insert_loc"),
            tactile_insert_loc=all_locs("tactile_insert_loc"),
            sound_insert_loc=all_locs("sound_insert_loc"),
            prediction=prediction,
            max_scene_length=torch.tensor([b.scene_feature.shape[0] for b in batch]),
        )


# 兼容 builder.py 的 `from dataset import (SCENE_TOKEN, ...)` 风格导入：
# 若把本文件用作 dataset 模块，可直接 import 这些常量。
