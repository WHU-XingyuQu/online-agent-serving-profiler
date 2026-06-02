"""Best-effort GPU metric snapshots for profiler events."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class GPUSnapshot:
    gpu_mem_allocated: int | None = None
    gpu_mem_reserved: int | None = None
    gpu_util: float | None = None
    metadata: dict[str, Any] | None = None

    def to_event_fields(self) -> dict[str, Any]:
        return {
            "gpu_mem_allocated": self.gpu_mem_allocated,
            "gpu_mem_reserved": self.gpu_mem_reserved,
            "gpu_util": self.gpu_util,
            "metadata": self.metadata or {},
        }


def sample_gpu() -> GPUSnapshot:
    """Return CUDA memory/utilization when available.

    The function never raises; unsupported hosts simply get ``None`` fields and
    the report marks GPU metrics as missing.
    """

    torch_snapshot = _sample_torch()
    if torch_snapshot.gpu_mem_allocated is not None or torch_snapshot.gpu_mem_reserved is not None:
        return torch_snapshot
    nvidia_smi = _sample_nvidia_smi()
    if nvidia_smi.gpu_util is not None:
        return nvidia_smi
    return GPUSnapshot(metadata={"gpu_metrics_available": False})


def _sample_torch() -> GPUSnapshot:
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return GPUSnapshot()
    try:
        if not torch.cuda.is_available():
            return GPUSnapshot(metadata={"torch_cuda_available": False})
        return GPUSnapshot(
            gpu_mem_allocated=int(torch.cuda.memory_allocated()),
            gpu_mem_reserved=int(torch.cuda.memory_reserved()),
            metadata={"source": "torch.cuda"},
        )
    except Exception as exc:
        return GPUSnapshot(metadata={"source": "torch.cuda", "error": str(exc)})


def _sample_nvidia_smi() -> GPUSnapshot:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except Exception as exc:
        return GPUSnapshot(metadata={"source": "nvidia-smi", "error": str(exc)})
    if proc.returncode != 0 or not proc.stdout.strip():
        return GPUSnapshot(metadata={"source": "nvidia-smi", "error": proc.stderr.strip()})
    try:
        line = proc.stdout.splitlines()[0]
        util, used_mb, total_mb = [float(part.strip()) for part in line.split(",")[:3]]
    except (ValueError, IndexError) as exc:
        return GPUSnapshot(metadata={"source": "nvidia-smi", "error": str(exc)})
    return GPUSnapshot(
        gpu_mem_allocated=int(used_mb * 1024 * 1024),
        gpu_mem_reserved=int(total_mb * 1024 * 1024),
        gpu_util=util,
        metadata={"source": "nvidia-smi"},
    )
