# 03 · 六大感官与模态建模

> MultiPLY 的"多感官"由六类信号构成。本文逐一说明**每类感官在代码中如何产生 / 注入 / 表示**，
> 并区分"几何模拟实时算出来的"与"靠资产标注注入的"。

---

## 0. 感官全景表

| 感官 | 来源方式 | 实时 vs 资产 | 关键代码 |
|------|----------|--------------|----------|
| 视觉 RGB | Habitat 相机渲染 | 实时渲染 | [`sim_conf`](../../simulator/utils/config.py:43) `rgba` 传感器 |
| 深度 Depth | Habitat 深度相机 | 实时渲染 | [`sim_conf`](../../simulator/utils/config.py:52) `depth` 传感器 |
| 语义 Semantic | Habitat 语义相机 | 实时渲染 | [`sim_conf`](../../simulator/utils/config.py:61) `semantic` 传感器 |
| 听觉 Audio | RIR 卷积源音频 | 实时模拟（声学传播） | [`calculate_audio`](../../simulator/multisensory_simulator.py:165) |
| 触觉/敲击 Tap | ObjectFolder 材质/敲击声 | 资产注入 | [`ObjectFolder`](../../simulator/utils/dataset_interface.py:312) |
| 温度 Temperature | bbox 温度标注 | 资产注入 | `BBOX_WITH_TEMPERATURE_DIR` / class_name 后缀 |

---

## 1. 视觉 / 深度 / 语义（三合一相机栈）

三者在 [`sim_conf()`](../../simulator/utils/config.py:39) 中作为三个 `CameraSensorSpec` 同时配置，共享：
- 分辨率 `720×720`（注释强调"h=w for scene scan"，正方形便于环视拼接）；
- 相机位置 `[0.0, 1.4, 0.0]`（相对 agent 抬高 1.4m，模拟人眼高度）；
- `PINHOLE` 针孔投影，朝向 `[0,0,0]`。

| uuid | sensor_type | 输出 | 用途 |
|------|-------------|------|------|
| `rgba` | COLOR | `[H,W,4]` RGBA | 物体外观、LLaVA 视觉编码输入 |
| `depth` | DEPTH | `[H,W]` 米制深度 | 深度反投影成点云（[`depth_map2points`](../../simulator/utils/reconstruct3d.py:18)） |
| `semantic` | SEMANTIC | `[H,W]` 实例 id | 按实例抠图、语义点云 |

合帧逻辑（[`parse_visual_observation`](../../simulator/grid_sampler.py:95)）：
```python
rgb   = cv2.cvtColor(obs["rgba"], COLOR_RGBA2RGB)              # 丢 alpha
frame = concat([rgb, depth[...,None], semantic[...,None]])    # [H,W,5]
```
即把三个传感器输出在通道维拼成统一的 `[H, W, 5]`（R,G,B,depth,semantic），后续全靠通道索引取用。

---

## 2. 语义 id 体系（区分原生 vs 注入物体）

- **HM3D 原生物体**：语义 id 来自 `<id>.semantic.txt`，由 [`get_semantic_labels`](../../simulator/grid_sampler.py:100) 解析为 `id→category`。
- **注入新物体**：在 [`MultisensorySimulator.__init__`](../../simulator/multisensory_simulator.py:33) 中分配 `semantic_id = 10000 + count`，并在 `_place_objs` 写入物体模板。

因此 `semantic >= 10000` 成为"这是我们额外放进去的可交互多感官物体"的判据，
在 [`feature_extractor`](../../simulator/feature_extractor.py:105)（注释掉的 `if semantic < 10000: continue`）和
[`semantic_extractor`](../../simulator/semantic_extractor.py:135)（`semantic >= 10000` 放行）中被使用。

---

## 3. 听觉（空间音频 / 双耳）

这是模拟器最"重"的物理模拟部分，依赖 Habitat 的 **RLR-Audio-Propagation**（sound-spaces 2.0 音频后端）。

### 3.1 音频传感器配置
[`sim_conf` audio 分支](../../simulator/utils/config.py:70)：
```python
_spec = habitat_sim.AudioSensorSpec()
_spec.uuid = "audio_sensor"                      # 名字必须叫这个，否则后端报错
_spec.channelLayout.type = ...Binaural           # 双耳
_spec.channelLayout.channelCount = 2
_spec.acousticsConfig.sampleRate = 16000         # RIR_SAMPLING_RATE
_spec.acousticsConfig.indirect = True            # 含间接反射（混响）
```

### 3.2 RIR → 空间音频的卷积
音频传感器在每个 agent 位姿输出的是 **RIR（房间脉冲响应）**，而非声音本身。
真正的空间音频由 [`calculate_audio()`](../../simulator/multisensory_simulator.py:165) 用源音频与 RIR 做卷积得到：

```python
rirs = [obs["audio_sensor"].T for obs in self.observations]   # 每步的双耳 RIR
audio_data = librosa.load(源音频路径, sr=16000)
for i in rirs:
    binaural = [fftconvolve(source_sound, i[:,ch]) for ch in 双声道]  # 卷积
    # 处理跨时间步的混响拖尾（reverb from previous time step）
```

物理含义：**RIR 描述"某点声源在 agent 双耳处的冲激响应"**，与干声卷积即得到"在该房间该位置听到的带空间感/混响的声音"。

### 3.3 音源设置
- [`set_audio_source(loc)`](../../simulator/multisensory_simulator.py:97)：把声源放在世界坐标 `loc`（通常是发声物体中心）。
- 源音频来自 [`AudioSet`](../../simulator/utils/dataset_interface.py:102)（详见 [`05_datasets_and_assets.md`](05_datasets_and_assets.md)）。
- 材质：`set_material_file` 可设声学材质，但代码注释指出 **sound-spaces 当时不支持材质**（[issue #111](https://github.com/facebookresearch/sound-spaces/issues/111)），故 `enableMaterials=False`。

---

## 4. 触觉 / 敲击声（ObjectFolder）

MultiPLY 不在几何引擎里实时算"摸起来什么手感 / 敲起来什么声"，而是接 **ObjectFolder** 数据集，把材质与敲击声作为**资产特征**注入：

- [`ObjectFolder`](../../simulator/utils/dataset_interface.py:312) 维护 `id→category`、`id→material`（Iron/Wood/Plastic/...）。
- [`get_objects(category)`](../../simulator/utils/dataset_interface.py:361)：按 `类别(材质)` 字符串（如 `cup(Glass)`）选出对应 3D 模型路径。
- [`embed_features()`](../../simulator/utils/dataset_interface.py:438)：用 **CLAP**（音频-语言对比模型）把每个物体的敲击声编码成特征 `.pt`。
- [`prepare_adapter_data()`](../../simulator/utils/dataset_interface.py:464)：构造问答样本 `"What's the material of the object? <Tap>"` → 材质标签，
  其中 `<Tap>` 即下游模型的"敲击感官 token"，对应注入的 CLAP 特征。

在场景描述里，ObjectFolder 物体会被打上 `(tapsound)` 标签（[`multi_modal_scene_description`](../../simulator/utils/dataset_interface.py:91)）。

---

## 5. 温度（资产标注）

温度同样不实时模拟，而是写在 bbox 标注里：

- 配置目录 `BBOX_WITH_TEMPERATURE_DIR`（[`config.py:18`](../../simulator/utils/config.py:18)）存放带温度的 bbox。
- 物体类别名通过后缀编码冷热，如 `..._hot` / `..._cold`，在采集时被 strip 掉还原类名
  （见 [`semantic_extractor`](../../simulator/semantic_extractor.py:223) 的 `.replace("_hot","").replace("_cold","")`）。
- 下游用 `<Temperature>` 类 token 表达该感官（与 dataset 侧的多感官 token 对应）。

---

## 6. Objaverse 物体的多感官标签

[`multi_modal_scene_description`](../../simulator/utils/dataset_interface.py:79) 给场景里不同来源物体打模态标签：

| 来源 | 追加标签 | 含义 |
|------|----------|------|
| `objaverse` | `(audio, tactile)` | 可发声 + 可触 |
| `objectfolder` | `(tapsound)` | 有敲击声/材质 |

这些标签会进入给 LLM 的"场景文字描述"，提示模型该物体具备哪些可交互感官。

---

## 7. 小结：实时模拟 vs 资产注入

```
实时由几何/物理引擎算出 ──►  RGB / Depth / Semantic / Audio(RIR卷积) / 物理抓放
资产层标注/预编码注入   ──►  触觉材质(ObjectFolder+CLAP) / 温度(bbox后缀) / 多感官标签
```

这种"重感官走实时、属性感官走资产"的划分，是 MultiPLY 在有限仿真能力下覆盖多模态的务实折中。

---

下一篇：[`04_geometry_and_coordinates.md`](04_geometry_and_coordinates.md) 讲坐标系与点云重建数学。
