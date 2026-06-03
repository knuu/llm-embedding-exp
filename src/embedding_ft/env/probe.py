from __future__ import annotations

import importlib.util
import platform
from dataclasses import dataclass
from typing import Any

import torch

from embedding_ft.config import RuntimeConfig


@dataclass(frozen=True)
class RuntimeProbeResult:
    device: str
    precision: str
    bf16_supported: bool
    fp16_supported: bool
    flash_attention_2_available: bool
    use_flash_attention_2: bool
    torch_version: str
    python_version: str
    platform: str
    cuda: dict[str, Any]
    mps: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "precision": self.precision,
            "bf16_supported": self.bf16_supported,
            "fp16_supported": self.fp16_supported,
            "flash_attention_2_available": self.flash_attention_2_available,
            "use_flash_attention_2": self.use_flash_attention_2,
            "torch_version": self.torch_version,
            "python_version": self.python_version,
            "platform": self.platform,
            "cuda": self.cuda,
            "mps": self.mps,
        }


def probe_runtime(runtime_config: RuntimeConfig) -> RuntimeProbeResult:
    device = _resolve_device(runtime_config.device)
    bf16_supported = _bf16_supported(device)
    fp16_supported = device in {"cuda", "mps"}
    flash_available = _flash_attention_available(device)

    if runtime_config.precision == "auto":
        if runtime_config.prefer_bf16 and bf16_supported:
            resolved_precision = "bf16"
        elif fp16_supported:
            resolved_precision = "fp16"
        else:
            resolved_precision = "fp32"
    else:
        resolved_precision = runtime_config.precision

    flash_setting = runtime_config.flash_attention_2
    use_flash_attention_2 = flash_available if flash_setting == "auto" else flash_setting
    if device != "cuda":
        use_flash_attention_2 = False

    if device == "cuda" and runtime_config.enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    return RuntimeProbeResult(
        device=device,
        precision=resolved_precision,
        bf16_supported=bf16_supported,
        fp16_supported=fp16_supported,
        flash_attention_2_available=flash_available,
        use_flash_attention_2=use_flash_attention_2,
        torch_version=torch.__version__,
        python_version=platform.python_version(),
        platform=platform.platform(),
        cuda=_cuda_info(),
        mps=_mps_info(),
    )


def _resolve_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _bf16_supported(device: str) -> bool:
    if device == "cuda":
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False
    if device == "mps":
        try:
            tensor = torch.ones((1,), device="mps", dtype=torch.bfloat16)
            return tensor.dtype == torch.bfloat16
        except Exception:
            return False
    return False


def _flash_attention_available(device: str) -> bool:
    if device != "cuda":
        return False
    return importlib.util.find_spec("flash_attn") is not None


def _cuda_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"available": False}
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    capability = torch.cuda.get_device_capability(index)
    return {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "current_device": index,
        "name": torch.cuda.get_device_name(index),
        "capability": [capability[0], capability[1]],
        "total_memory": props.total_memory,
    }


def _mps_info() -> dict[str, Any]:
    if not hasattr(torch.backends, "mps"):
        return {"built": False, "available": False}
    info: dict[str, Any] = {
        "built": bool(torch.backends.mps.is_built()),
        "available": bool(torch.backends.mps.is_available()),
    }
    for attr in ("get_name", "get_core_count"):
        if hasattr(torch.mps, attr):
            try:
                info[attr.removeprefix("get_")] = getattr(torch.mps, attr)()
            except Exception:
                pass
    return info
