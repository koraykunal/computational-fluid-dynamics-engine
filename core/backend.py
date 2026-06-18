from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False


@dataclass(frozen=True)
class Backend:
    name: str
    xp: Any

    def __post_init__(self):
        if self.name == "gpu" and self.xp is None:
            raise RuntimeError("GPU backend oluşturulamaz: CuPy yüklü değil")

    def to_device(self, array: np.ndarray):
        if self.name == "gpu":
            return cp.asarray(array)
        return array

    def to_host(self, array) -> np.ndarray:
        if self.name == "gpu":
            return cp.asnumpy(array)
        if isinstance(array, np.ndarray):
            return array
        return np.asarray(array)


_CPU_BACKEND = Backend(name="cpu", xp=np)
_GPU_BACKEND = Backend(name="gpu", xp=cp) if HAS_CUPY else None

_gpu_available_cache: bool | None = None


def get_backend(name: str = "cpu") -> Backend:
    if name == "gpu":
        if _GPU_BACKEND is not None:
            return _GPU_BACKEND
        raise RuntimeError("GPU backend requested but CuPy is not available")
    return _CPU_BACKEND


def gpu_available() -> bool:
    global _gpu_available_cache
    if _gpu_available_cache is not None:
        return _gpu_available_cache
    if not HAS_CUPY:
        _gpu_available_cache = False
        return False
    try:
        cp.cuda.runtime.getDeviceCount()
        _gpu_available_cache = True
    except cp.cuda.runtime.CUDARuntimeError:
        _gpu_available_cache = False
    return _gpu_available_cache
