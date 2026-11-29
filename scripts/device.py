"""One place that knows what this machine can run: NVIDIA (cuda), Apple silicon (mps) or plain CPU.

Every model script asks here instead of assuming CUDA, so the same commands work on a Windows/Linux PC with an
NVIDIA card and on a Mac. Set BUILD_STUDIO_DEVICE=cpu|mps|cuda to force one.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def python():
    """The Python running this script (the project's venv on any OS), for launching stage subprocesses."""
    return sys.executable


def best():
    forced = os.environ.get("BUILD_STUDIO_DEVICE")
    if forced:
        return forced
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def dtype(device=None):
    import torch
    return torch.float32 if (device or best()) == "cpu" else torch.float16


def peak_memory_gb(device=None):
    import torch
    d = device or best()
    if d == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if d == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return 0.0


def free(device=None):
    import gc
    import torch
    gc.collect()
    d = device or best()
    if d == "cuda":
        torch.cuda.empty_cache()
    elif d == "mps":
        torch.mps.empty_cache()


def has_hunyuan_paint():
    """Hunyuan Paint needs NVIDIA (custom CUDA rasteriser) plus its compiled add-ons."""
    if best() != "cuda":
        return False
    try:
        sys.path.insert(0, str(ROOT / "Hunyuan3D-2"))
        import custom_rasterizer  # noqa: F401
        return True
    except Exception:
        return False
