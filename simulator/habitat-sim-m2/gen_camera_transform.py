"""
为一个 habitat 场景生成 viewer 可用的「初始相机位姿文件」。

解决问题：habitat-sim 的 GUI viewer 默认 agent 出生点可能落在墙体内/地板下/贴墙，
导致窗口画面是黑色或一片纯色。本脚本用 pathfinder 找一个可导航点，
把 agent / sensor 放到该点（sensor 抬高 1.5m），写成 viewer 的 transform 文件格式。

文件格式（与 viewer.cpp 的 loadTransformFromFile 对应）:
  两行, 每行 16 个浮点数 = 一个列主序(column-major) 4x4 刚体变换矩阵
  第一行 = agent 变换, 第二行 = sensor 变换

用法:
    python gen_camera_transform.py <scene.glb> <out_camera.txt>
"""
import sys

import numpy as np

import habitat_sim


def col_major_str(m: np.ndarray) -> str:
    # Magnum Matrix4.data() 是列主序：先第 0 列的 4 个元素，再第 1 列 ...
    vals = []
    for col in range(4):
        for row in range(4):
            vals.append(f"{m[row, col]:.6f}")
    return " ".join(vals)


def main(scene: str, out: str) -> None:
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = scene
    backend.enable_physics = False

    cam = habitat_sim.CameraSensorSpec()
    cam.uuid = "rgba"
    cam.sensor_type = habitat_sim.SensorType.COLOR
    cam.resolution = [256, 256]
    cam.position = [0.0, 1.5, 0.0]
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [cam]

    with habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent_cfg])) as sim:
        if sim.pathfinder.is_loaded:
            nav = sim.pathfinder.get_random_navigable_point()
        else:
            b = sim.pathfinder.get_bounds()
            nav = np.array(
                [(b[0][0] + b[1][0]) / 2, b[0][1] + 0.1, (b[0][2] + b[1][2]) / 2]
            )

    agent = np.eye(4, dtype=np.float32)
    agent[0, 3], agent[1, 3], agent[2, 3] = float(nav[0]), float(nav[1]), float(nav[2])
    sensor = np.eye(4, dtype=np.float32)
    sensor[0, 3], sensor[1, 3], sensor[2, 3] = (
        float(nav[0]),
        float(nav[1]) + 1.5,
        float(nav[2]),
    )

    with open(out, "w") as f:
        f.write(col_major_str(agent) + " \n")
        f.write(col_major_str(sensor) + " \n")
    print(f"  相机初始位置 = {tuple(round(float(x), 3) for x in nav)} -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python gen_camera_transform.py <scene.glb> <out_camera.txt>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
