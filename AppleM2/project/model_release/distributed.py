"""
distributed 模块的本地桩（Apple M2 单机 debug 用）

原始 fsdp_train.py 顶部有：
    from distributed import init_distributed_device, world_info_from_env
但仓库中并不存在 distributed.py。本文件提供一个**单机/无分布式**的最小实现，
使训练脚本在 M2（mps/cpu）上无需任何分布式后端即可运行。

云端多卡训练时应替换为真正的实现（参考 OpenFlamingo 的 distributed.py，
用环境变量 LOCAL_RANK/RANK/WORLD_SIZE + init_process_group(nccl)）。

用法：把本文件复制/链接为 model_release/distributed.py，
或将本目录加入 PYTHONPATH 后 `import distributed_stub as distributed`。
"""

import os
import torch


def world_info_from_env():
    """返回 (local_rank, global_rank, world_size)。

    单机 debug 默认全 0/1；若设置了环境变量则读取，方便后续平滑切到多卡。
    """
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    return local_rank, global_rank, world_size


def init_distributed_device(args):
    """初始化设备。

    单机 debug：不调用 init_process_group，直接返回可用设备。
    - cuda 可用 -> "cuda:{local_rank}"
    - mps 可用  -> "mps"
    - 否则      -> "cpu"
    """
    if torch.cuda.is_available():
        device = f"cuda:{getattr(args, 'local_rank', 0)}"
        torch.cuda.set_device(device)
        # 多卡时这里才需要 init_process_group；单机单卡可省略
        if getattr(args, "world_size", 1) > 1:
            torch.distributed.init_process_group(
                backend=getattr(args, "dist_backend", "nccl"),
                init_method=getattr(args, "dist_url", "env://"),
                world_size=args.world_size,
                rank=args.rank,
            )
        return device

    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"

    return "cpu"
