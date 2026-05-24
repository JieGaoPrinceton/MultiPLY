"""
habitat-sim Apple M2 最小冒烟测试。

验证：从源码编译的 habitat-sim 能在 M2(arm64/MPS) 上
1) import 成功；2) 创建 Simulator；3) 渲染 RGB 观测；4) 暴露动作空间。

不依赖任何场景资产（使用空场景 scene_id="NONE"），可离线运行。

运行：
    cd simulator/habitat-sim
    ./.venv/bin/python ../habitat-sim-m2/smoke_test.py
"""
import habitat_sim


def main() -> None:
    print("habitat_sim", habitat_sim.__version__)

    # 后端配置：空场景，无需下载资产
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = "NONE"
    backend.enable_physics = False

    # 一个 RGB 相机传感器（人眼高度 1.5m）
    cam = habitat_sim.CameraSensorSpec()
    cam.uuid = "rgba"
    cam.sensor_type = habitat_sim.SensorType.COLOR
    cam.resolution = [128, 128]
    cam.position = [0.0, 1.5, 0.0]

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [cam]

    cfg = habitat_sim.Configuration(backend, [agent_cfg])

    with habitat_sim.Simulator(cfg) as sim:
        assert len(sim.agents) == 1
        obs = sim.get_sensor_observations()
        rgba = obs["rgba"]
        print("RGB 观测 shape =", rgba.shape, "dtype =", rgba.dtype)
        actions = list(sim.agents[0].agent_config.action_space.keys())
        print("可用动作:", actions)
        assert rgba.shape == (128, 128, 4)
        print("✅ habitat-sim 在 Apple M2 上从源码编译并成功运行")


if __name__ == "__main__":
    main()
