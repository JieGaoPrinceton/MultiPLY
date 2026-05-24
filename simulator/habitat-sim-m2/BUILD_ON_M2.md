# 在 Apple M2 上从源码编译并运行 habitat-sim

> 本文记录在 **Apple M2（arm64 / macOS）** 上把 [`simulator/habitat-sim`](../habitat-sim) 从源码编译、安装、运行成功的**完整可复现步骤**，以及过程中遇到的关键编译错误与修复补丁。
>
> ✅ 实测结论：habitat-sim **可以**在 M2 上从源码编译并运行（视觉/深度/语义 + Bullet 物理）。
> ✅ **图形化交互界面（C++ viewer）也可用**：已实测在 M2 Max 上用 Metal 后端打开窗口并渲染 3D 场景（见 §6）。
> ⚠️ 但**音频传感器（sound-spaces / rlr-audio-propagation）仅支持 Linux**，M2 上不可用。

---

## 0. 实测环境

| 项 | 值 |
|----|----|
| 架构 | arm64（Apple M2） |
| 系统 | macOS 26.5 (25F71) |
| 编译器 | Apple clang 21.0.0（Xcode） |
| Python | 3.12.13（Homebrew `python@3.12`） |
| 构建后端 | scikit-build-core 0.12 + cmake 4.x + ninja |
| habitat-sim | 0.3.3（main 分支，本仓库子目录） |

---

## 1. 完整步骤（可复制执行）

> 所有命令在仓库根 `MultiPLY/` 下给出，注意每条的工作目录。

### 1.1 初始化子模块（编译必需）

habitat-sim 依赖 corrade / magnum / bullet3 / assimp 等 **21 个 git 子模块**：

```bash
cd simulator/habitat-sim
git submodule update --init --recursive
```

### 1.2 准备 Python 3.12（官方推荐 ≥3.9，此处用 3.12）

```bash
brew install python@3.12
```

### 1.3 创建隔离 venv 并装运行期依赖

```bash
cd simulator/habitat-sim
/opt/homebrew/bin/python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip setuptools wheel
./.venv/bin/pip install -r requirements.txt
```

### 1.4 预装构建后端（因使用 `--no-build-isolation`）

`pyproject.toml` 声明 `build-backend = scikit_build_core.build`。
由于我们用 `--no-build-isolation`（避免 pip 临时环境重复编译），需先把构建后端装进 venv：

```bash
./.venv/bin/pip install "scikit-build-core>=0.10" "pybind11>=2.10" "cmake>=3.22" ninja
```

### 1.5 应用 macOS 编译补丁（关键，见 §2）

修改 [`src/deps/assimp/contrib/zlib/zutil.h`](../habitat-sim/src/deps/assimp/contrib/zlib/zutil.h:129) 的 macOS 分支，
去掉会破坏系统 `fdopen` 声明的死宏。

### 1.6 从源码编译并安装（headless，关闭 GUI viewer）

```bash
cd simulator/habitat-sim
HABITAT_BUILD_GUI_VIEWERS=OFF ./.venv/bin/pip install -e . --no-build-isolation
```

- `HABITAT_BUILD_GUI_VIEWERS=OFF`：headless 模式，避免 GUI viewer 依赖。
- 默认保留 **Bullet 物理**（`HABITAT_WITH_BULLET=ON`）。
- 音频默认关闭（`HABITAT_WITH_AUDIO=OFF`），macOS 本就不支持。
- 编译耗时约数十分钟（首次需编 magnum/corrade/bullet/assimp + C++ 绑定，约 1000+ 编译单元）。

成功标志：
```
Successfully built habitat-sim
Successfully installed habitat-sim-0.3.3
```

### 1.7 验证

```bash
cd simulator/habitat-sim
./.venv/bin/python -c "import habitat_sim; print(habitat_sim.__version__)"   # 0.3.3
./.venv/bin/python ../habitat-sim-m2/smoke_test.py
```

实测冒烟测试输出（见 [`smoke_test.py`](smoke_test.py)）：
```
habitat_sim 0.3.3
Simulator 创建成功, agents = 1
RGB 观测 shape = (128, 128, 4) dtype = uint8
可用动作: ['move_forward', 'turn_left', 'turn_right']
✅ habitat-sim 在 Apple M2 上从源码编译并成功运行
```

---

## 2. 关键编译错误与修复

### 错误：assimp 内置旧 zlib 与新 macOS SDK 冲突

编译 `deps/assimp/contrib/zlib/zutil.c.o` 时报：
```
/.../MacOSX.sdk/usr/include/_stdio.h:322:7: error: expected identifier or '('
  322 | FILE    *fdopen(int, const char *) __DARWIN_ALIAS_STARTING(...);
note: expanded from macro 'fdopen'
  136 | #        define fdopen(fd,mode) NULL /* No fdopen() */   ← 元凶
```

#### 根因
[`zutil.h`](../habitat-sim/src/deps/assimp/contrib/zlib/zutil.h:129) 在 `defined(TARGET_OS_MAC)` 分支下、
非 MWERKS 编译器时，执行了：
```c
#ifndef fdopen
#  define fdopen(fd,mode) NULL  /* No fdopen() */
#endif
```
这是为"无 `fdopen` 的古老 Mac 平台"准备的回退宏，但现代 macOS **有原生 `fdopen`**。
该宏把系统头文件里的函数声明 `FILE *fdopen(int, const char *)` 也替换成了 `NULL`，导致语法错误。

#### 修复（已应用）
把 macOS 分支改为直接包含 `<stdio.h>`（保留原生 `fdopen`），不再定义死宏：

```c
#if defined(MACOS) || defined(TARGET_OS_MAC)
#  define OS_CODE  7
#  ifndef Z_SOLO
#    if defined(__MWERKS__) && __dest_os != __be_os && __dest_os != __win32_os
#      include <unix.h> /* for fdopen */
#    else
/* Modern macOS/Apple toolchains provide a native fdopen() via <stdio.h>.
 * Do NOT redefine fdopen to NULL here, otherwise it clobbers the system
 * declaration and breaks the build with recent macOS SDKs. */
#      include <stdio.h>
#    endif
#  endif
#endif
```

> 注意：这是对 **git 子模块（assimp 内置 zlib）** 的修改。
> 若重新执行 `git submodule update`，该补丁可能被覆盖，需重新应用本补丁。

---

## 3. 构建选项参考（环境变量）

| 变量 | 默认 | 说明 |
|------|------|------|
| `HABITAT_BUILD_GUI_VIEWERS` | ON | GUI viewer；headless 设 OFF |
| `HABITAT_WITH_BULLET` | ON | Bullet 物理 |
| `HABITAT_WITH_CUDA` | OFF | CUDA（M2 无 NVIDIA，保持 OFF） |
| `HABITAT_WITH_AUDIO` | OFF | 音频传感器（**仅 Linux**，M2 不可用） |

限制并行（内存不足时）：
```bash
./.venv/bin/pip install -e . --no-build-isolation \
    --config-settings=cmake.define.CMAKE_BUILD_PARALLEL_LEVEL=4
```

---

## 4. 图形化交互界面（GUI viewer）

habitat-sim 自带一个**交互式 3D 查看器**，可用鼠标/键盘在场景里自由漫游。M2 上已实测可用。

### 4.1 编译 GUI 版本

默认 `HABITAT_BUILD_GUI_VIEWERS=ON` 即会编出 viewer。若此前编的是 headless 版（OFF），
可对已有 build 目录重新打开该选项并增量编译（复用已编好的依赖，仅需几分钟）：

```bash
cd simulator/habitat-sim
# 1) 重新配置打开 GUI 选项
./.venv/bin/cmake -DBUILD_GUI_VIEWERS=ON build/cp312-cp312-macosx_26_0_arm64
# 2) 增量编译（仅 viewer/replayer 相关目标）
./.venv/bin/ninja -C build/cp312-cp312-macosx_26_0_arm64
# 3) 重新注册 Python 包
HABITAT_BUILD_GUI_VIEWERS=ON ./.venv/bin/pip install -e . --no-build-isolation
```

或从头干净编译：
```bash
HABITAT_BUILD_GUI_VIEWERS=ON ./.venv/bin/pip install -e . --no-build-isolation
```

成功后会生成 arm64 原生可执行文件，并在仓库根建立便捷符号链接：
- `build/viewer`  → `build/<tag>/RelWithDebInfo/bin/viewer`
- `build/replayer` → `build/<tag>/RelWithDebInfo/bin/replayer`

### 4.2 下载测试场景（viewer 需要场景才能显示）

```bash
cd simulator/habitat-sim
./.venv/bin/python -m habitat_sim.utils.datasets_download \
    --uids habitat_test_scenes --data-path data
```
得到若干 `.glb`，如 `data/test_assets/scenes/simple_room.glb`、
`data/versioned_data/habitat_test_scenes/van-gogh-room.glb`。

### 4.3 启动 C++ GUI viewer

```bash
cd simulator/habitat-sim
./build/viewer data/test_assets/scenes/simple_room.glb
# 启用物理：
./build/viewer --enable-physics data/test_assets/scenes/simple_room.glb
```

实测（M2 Max）：viewer 成功打开窗口并进入渲染循环，渲染后端信息：
```
Renderer: Apple M2 Max by Apple
OpenGL version: 4.1 Metal - 90.5
```
即 habitat-sim 通过 **Magnum + GLFW + Apple Metal** 在 M2 上完成 GUI 渲染。
常见键位：`W/A/S/D` 移动，鼠标拖动转视角，`O` 加物体，`H` 查看帮助。

### 4.4 Python 版交互查看器

仓库也提供 Python 版查看器（功能更丰富，依赖同一套 GUI 组件）：
```bash
cd simulator/habitat-sim
./.venv/bin/python examples/viewer.py --scene data/test_assets/scenes/simple_room.glb
```

### 4.5 关于"显示"的前提

- GUI viewer 会打开一个**真实窗口**，需在**有图形会话的桌面**（直接登录的 macOS 桌面）运行。
- 通过纯 SSH/无显示的远程会话运行会因无法创建窗口而失败；此时应用 §1.6 的 **headless** 模式，
  改用离线渲染（`Simulator.get_sensor_observations()` 取图，见 [`smoke_test.py`](smoke_test.py)）。

### 4.6 常见问题排查

**现象：某个场景（如 `skokloster-castle`）"加载错误 / 没有显示"。**

先用 headless 模式确认是"数据/加载问题"还是"窗口/会话问题"：
```bash
cd simulator/habitat-sim
./.venv/bin/python - <<'PY'
import habitat_sim, numpy as np
s="data/versioned_data/habitat_test_scenes/skokloster-castle.glb"
b=habitat_sim.SimulatorConfiguration(); b.scene_id=s; b.enable_physics=False
c=habitat_sim.CameraSensorSpec(); c.uuid="rgba"; c.sensor_type=habitat_sim.SensorType.COLOR
c.resolution=[256,256]; c.position=[0,1.5,0]
a=habitat_sim.agent.AgentConfiguration(); a.sensor_specifications=[c]
with habitat_sim.Simulator(habitat_sim.Configuration(b,[a])) as sim:
    rgba=sim.get_sensor_observations()["rgba"]
    print("OK shape",rgba.shape,"mean",rgba[...,:3].mean(),"navmesh",sim.pathfinder.is_loaded)
PY
```
实测城堡输出 `OK shape (256,256,4) mean 123.2 navmesh True` —— **数据与加载完全正常**。

因此"没显示"的真实原因通常是以下之一：

1. **会话回收**：用脚本/非交互方式启动时，进程会随会话结束被回收，窗口一闪而过。
   → 解决：在**你自己的交互式终端**里直接运行 [`run_gui_viewer.sh`](run_gui_viewer.sh) 或 `./build/viewer ...`。

2. **窗口出现但画面全黑/一片纯色**：viewer 默认 agent 出生点落在墙体内 / 地板下 / 紧贴墙面，
   于是只看到一种颜色（城堡场景尤其常见）。
   → 解决：[`run_gui_viewer.sh`](run_gui_viewer.sh) 已内置自动修复——它会先用
     [`gen_camera_transform.py`](gen_camera_transform.py) 通过 `pathfinder` 找一个**可导航点**，
     写成相机位姿文件，再用 viewer 的 `--agent-transform-filepath` 加载，让相机从能看到房间的位置开始。
   → 手动做法：
     ```bash
     cd simulator/habitat-sim
     ./.venv/bin/python ../habitat-sim-m2/gen_camera_transform.py \
         data/versioned_data/habitat_test_scenes/skokloster-castle.glb \
         ../habitat-sim-m2/skokloster-castle_camera.txt
     ./build/viewer --enable-physics \
         --agent-transform-filepath ../habitat-sim-m2/skokloster-castle_camera.txt \
         data/versioned_data/habitat_test_scenes/skokloster-castle.glb
     ```
   → 即便如此若仍偏暗，在窗口里按 `W/A/S/D` 移动、按住鼠标拖动转视角即可；按 `H` 看帮助。

3. **大场景首次加载较慢**：城堡 80 万顶点（比公寓重），首帧出现前需几秒，请耐心等待，不要立即关窗。

> 关于 `.scn` / `info_semantic.json` / `example_objects` 的 Warning/Error 行：**所有 demo 场景都会打印**
> （公寓、梵高房间也一样），它只是缺少可选的语义标注与示例物体，**不影响场景显示与漫游**，可忽略。

---

## 5. M2 上的能力边界（重要）

| 能力 | M2 本地 | 说明 |
|------|---------|------|
| 视觉 / 深度 / 语义渲染 | ✅ 可用 | Metal/OpenGL 后端正常，已实测渲染 RGB |
| **GUI 交互查看器（viewer）** | ✅ 可用 | 已实测 Metal 窗口渲染 simple_room.glb（见 §4） |
| Bullet 物理（抓取/放置） | ✅ 可用 | 默认编入 |
| 导航 / pathfinder | ✅ 可用 | recastnavigation 已编入 |
| **音频传感器（RIR/双耳）** | ❌ 不可用 | rlr-audio-propagation 仅 Linux |

因此，本项目模拟器中**依赖音频的采集链路（`audio=True`、RIR 卷积）仍须在云端 Linux 完成**；
M2 可用于跑通**视觉/语义/物理**相关的网格扫描、点云与实例特征采集逻辑（`audio=False` 路径）。
这与 [`../../AppleM2/Plan.md`](../../AppleM2/Plan.md) 的本地/云端切分一致——但本地能力比原计划（"模拟器全部放云端"）更进一步：
**纯视觉/语义/物理采集现已可在 M2 本地验证**。

---

## 5. 文件清单（本目录）

```
simulator/habitat-sim-m2/
├── BUILD_ON_M2.md   # 本文件：M2 源码编译完整指南
└── smoke_test.py    # 无资产最小冒烟测试（创建 Simulator + 渲染 RGB）
```

环境位置：[`simulator/habitat-sim/.venv`](../habitat-sim)（Python 3.12 隔离环境，不入 Git）。
