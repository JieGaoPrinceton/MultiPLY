"""
设备抽象工具（Apple M2 适配）

用于屏蔽 cuda / mps / cpu 的硬件差异，使同一套训练代码可在：
- 本地 Apple M2（mps，或回退 cpu）做小规模逻辑 debug
- 云端 NVIDIA GPU（cuda）做全量训练

用法：
    from device_utils import get_device, empty_cache, autocast_ctx
    DEVICE = get_device()
    tensor = tensor.to(DEVICE)
"""

import contextlib
import torch


def get_device(prefer: str = "auto") -> str:
    """返回当前可用的最佳设备字符串。

    prefer:
        "auto"  -> cuda > mps > cpu
        "cpu"   -> 强制 cpu（MPS 偶发算子不支持时的兜底）
        "cuda"/"mps" -> 指定，但不可用时回退
    """
    if prefer == "cpu":
        return "cpu"
    if prefer == "cuda" and torch.cuda.is_available():
        return "cuda"
    if prefer == "mps" and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"

    # auto
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_cuda(device: str) -> bool:
    return str(device).startswith("cuda")


def is_mps(device: str) -> bool:
    return str(device).startswith("mps")


def empty_cache(device: str) -> None:
    """跨设备的显存/缓存清理。"""
    if is_cuda(device):
        torch.cuda.empty_cache()
    elif is_mps(device):
        # torch.mps.empty_cache 在较新版本可用
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    # cpu 无需处理


@contextlib.contextmanager
def autocast_ctx(device: str, enabled: bool = False, dtype=None):
    """跨设备 autocast 上下文。

    - 在 MPS 上 fp16/autocast 支持不完整，默认 enabled=False（即 fp32），最稳。
    - 在 cuda 上可按需开启混合精度。
    """
    if not enabled:
        yield
        return

    if is_cuda(device):
        with torch.autocast(device_type="cuda", dtype=dtype or torch.float16):
            yield
    elif is_mps(device):
        # MPS 的 autocast 支持有限，谨慎使用；这里仍尝试以 cpu 路径包裹关键算子
        with torch.autocast(device_type="cpu", dtype=dtype or torch.bfloat16):
            yield
    else:
        with torch.autocast(device_type="cpu", dtype=dtype or torch.bfloat16):
            yield


def device_summary() -> str:
    dev = get_device()
    lines = [
        f"selected device : {dev}",
        f"cuda available  : {torch.cuda.is_available()}",
        f"mps available   : {getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()}",
        f"torch version   : {torch.__version__}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(device_summary())
