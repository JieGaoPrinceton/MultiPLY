"""
Headless 渲染任意 habitat 场景的 4 向预览图（无需 GUI 窗口）。

当 GUI viewer 因会话/显示问题"看不到画面"时，用本脚本可离线确认场景数据/渲染是否正常，
并直接产出 PNG 预览图。

用法（在 simulator/habitat-sim 目录下）:
    ./.venv/bin/python ../habitat-sim-m2/render_preview.py \
        data/versioned_data/habitat_test_scenes/skokloster-castle.glb

输出: simulator/habitat-sim-m2/<场景名>_preview/<场景名>_{000,090,180,270}.png
"""
import os
import sys

import imageio
import numpy as np

import habitat_sim
from habitat_sim.utils.common import quat_from_angle_axis


def render(scene_path: str) -> None:
    name = os.path.splitext(os.path.basename(scene_path))[0]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}_preview")
    os.makedirs(out_dir, exist_ok=True)

    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = scene_path
    backend.enable_physics = False

    cam = habitat_sim.CameraSensorSpec()
    cam.uuid = "rgba"
    cam.sensor_type = habitat_sim.SensorType.COLOR
    cam.resolution = [512, 512]
    cam.position = [0.0, 1.5, 0.0]  # 注意：必须是全浮点，否则类型不兼容

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [cam]
    cfg = habitat_sim.Configuration(backend, [agent_cfg])

    with habitat_sim.Simulator(cfg) as sim:
        if sim.pathfinder.is_loaded:
            pos = sim.pathfinder.get_random_navigable_point()
        else:
            bounds = sim.pathfinder.get_bounds()
            pos = np.array(
                [
                    (bounds[0][0] + bounds[1][0]) / 2,
                    1.5,
                    (bounds[0][2] + bounds[1][2]) / 2,
                ]
            )
        for deg in [0, 90, 180, 270]:
            st = habitat_sim.AgentState()
            st.position = pos
            st.rotation = quat_from_angle_axis(np.deg2rad(deg), np.array([0.0, 1.0, 0.0]))
            sim.agents[0].set_state(st)
            rgba = sim.get_sensor_observations()["rgba"]
            path = os.path.join(out_dir, f"{name}_{deg:03d}.png")
            imageio.imwrite(path, rgba[..., :3])
            print(f"保存 {path}  像素均值={rgba[..., :3].mean():.1f}")
    print(f"✅ {name} 预览图已生成于 {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python render_preview.py <scene.glb>")
        sys.exit(1)
    render(sys.argv[1])
