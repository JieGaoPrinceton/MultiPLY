#!/bin/bash
# 在 Apple M2 上用 GUI viewer 打开 habitat-sim 的 demo 场景。
#
# ⚠️ 必须在「你自己的交互式终端」里直接运行本脚本，GUI 窗口才会持续显示。
#    若由自动化/非交互会话启动，进程会在会话结束时被回收，窗口只一闪而过。
#
# 用法:
#   ./run_gui_viewer.sh                 # 默认打开 apartment_1（公寓）
#   ./run_gui_viewer.sh van-gogh-room   # 打开梵高房间（带语义）
#   ./run_gui_viewer.sh skokloster      # 打开城堡
#   ./run_gui_viewer.sh simple          # 打开最小测试房间
#
# 交互键位: W/A/S/D 移动, 鼠标拖动转视角, O 加物体, H 帮助, ESC 退出
#
# 本脚本会自动把相机初始位置放到场景的「可导航点」，避免出生在墙里导致黑屏/纯色。
set -e

SELF_DIR="$(cd "$(dirname "$0")" && pwd)"
HSIM_DIR="$(cd "$SELF_DIR/../habitat-sim" && pwd)"
VIEWER="$HSIM_DIR/build/viewer"
PYBIN="$HSIM_DIR/.venv/bin/python"
TEST_SCENES="$HSIM_DIR/data/versioned_data/habitat_test_scenes"
TEST_ASSETS="$HSIM_DIR/data/test_assets/scenes"

case "${1:-apartment}" in
  apartment|apartment_1) SCENE="$TEST_SCENES/apartment_1.glb" ;;
  van-gogh|van-gogh-room|gogh) SCENE="$TEST_SCENES/van-gogh-room.glb" ;;
  skokloster|castle) SCENE="$TEST_SCENES/skokloster-castle.glb" ;;
  simple|simple_room) SCENE="$TEST_ASSETS/simple_room.glb" ;;
  *) SCENE="$1" ;;  # 直接传 glb 路径
esac

if [ ! -f "$VIEWER" ]; then
  echo "❌ 未找到 GUI viewer: $VIEWER"
  echo "   请先以 GUI 模式编译 (见 BUILD_ON_M2.md §4)。"
  exit 1
fi
if [ ! -f "$SCENE" ]; then
  echo "❌ 未找到场景: $SCENE"
  echo "   请先下载测试场景: "
  echo "   cd $HSIM_DIR && ./.venv/bin/python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path data"
  exit 1
fi

# 为该场景生成「可导航点」相机初始位姿文件（避免出生在墙里导致黑屏/纯色）
SCENE_NAME="$(basename "$SCENE" .glb)"
CAM_FILE="$SELF_DIR/${SCENE_NAME}_camera.txt"
if [ -x "$PYBIN" ]; then
  echo "▶ 计算 $SCENE_NAME 的可导航初始相机位置..."
  ( cd "$HSIM_DIR" && "$PYBIN" "$SELF_DIR/gen_camera_transform.py" "$SCENE" "$CAM_FILE" ) || CAM_FILE=""
else
  CAM_FILE=""
fi

echo "▶ 打开 GUI viewer: $SCENE"
echo "  提示：窗口可能弹在其它窗口后面。若看不到，请在 Dock 找 'viewer' 或用 Cmd+Tab 切换。"
echo "  日志里的 SemanticScene/SSD '.scn' Error 是无害警告（所有场景都有），不影响显示。"
echo "  窗口出现后：W/A/S/D 移动，按住鼠标拖动转视角，H 帮助，ESC 退出。"

# 启动后台任务：等几秒待窗口创建，再用 AppleScript 把 viewer 窗口提到最前面
(
  sleep 3
  osascript -e 'tell application "System Events"
    set procs to (every process whose name contains "viewer")
    repeat with p in procs
      set frontmost of p to true
    end repeat
  end tell' >/dev/null 2>&1 || true
) &

# 前台运行 viewer：在你自己的终端里运行时，窗口会一直存在，直到你按 ESC / 关闭窗口
if [ -n "$CAM_FILE" ] && [ -f "$CAM_FILE" ]; then
  exec "$VIEWER" --enable-physics --agent-transform-filepath "$CAM_FILE" "$SCENE"
else
  exec "$VIEWER" --enable-physics "$SCENE"
fi
