#!/usr/bin/env python
"""Report GeoConceptNet size and a synthetic CPU forward/backward smoke run."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for import_root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from geoconcept_xai.models.geoconceptnet import (  # noqa: E402
    GeoConceptNet,
    GeoConceptNetConfig,
    count_trainable_parameters,
    parameter_count_by_module,
)


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "geoconceptnet.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "geoconceptnet" / "architecture_benchmark.json"
)


def process_memory_bytes() -> dict[str, int | str | None]:
    """Return process working-set high-water mark where the OS exposes it."""
    if os.name != "nt":
        return {
            "method": "Windows GetProcessMemoryInfo unavailable",
            "peak_working_set_bytes": None,
        }

    from ctypes import wintypes

    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    psapi = ctypes.WinDLL("psapi.dll", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
    get_process = kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = psapi.GetProcessMemoryInfo
    get_memory.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCountersEx),
        wintypes.DWORD,
    ]
    get_memory.restype = wintypes.BOOL
    counters = ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "method": "Windows GetProcessMemoryInfo peak working set",
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
    }


def _benchmark(config_path: Path, output_path: Path) -> dict[str, Any]:
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    architecture = GeoConceptNetConfig.from_dict(run_config["architecture"])
    settings = run_config["smoke_benchmark"]
    if settings["device"] != "cpu":
        raise ValueError("This smoke benchmark is configured for CPU only")
    if settings["optimizer_steps"] != 0:
        raise ValueError("The architecture smoke benchmark must not train")

    seed = int(settings["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(settings["cpu_threads"]))
    torch.set_num_interop_threads(1)

    model = GeoConceptNet(architecture).cpu()
    model.train()
    batch_size = int(settings["batch_size"])
    inputs = torch.randn(batch_size, 13, 64, 64)
    labels = torch.randint(0, architecture.num_classes, (batch_size,))

    def forward_backward() -> float:
        model.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = F.cross_entropy(outputs.logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Synthetic smoke loss is not finite")
        loss.backward()
        return float(loss.detach())

    for _ in range(int(settings["warmup_iterations"])):
        forward_backward()

    durations = []
    losses = []
    for _ in range(int(settings["measured_iterations"])):
        started = time.perf_counter()
        losses.append(forward_backward())
        durations.append(time.perf_counter() - started)

    component_counts = parameter_count_by_module(model)
    total_parameters = count_trainable_parameters(model)
    if sum(component_counts.values()) != total_parameters:
        raise RuntimeError("Parameter breakdown does not sum to the model total")
    memory = process_memory_bytes()
    report = {
        "model_name": "GeoConceptNet",
        "status": "architecture smoke benchmark only; no training",
        "model_config": architecture.to_dict(),
        "input_shape": [batch_size, 13, 64, 64],
        "input_source": settings["input_source"],
        "optimizer_steps": 0,
        "trainable_parameter_count": total_parameters,
        "trainable_parameters_by_component": component_counts,
        "benchmark": {
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "warmup_iterations": int(settings["warmup_iterations"]),
            "measured_iterations": len(durations),
            "forward_backward_seconds": durations,
            "mean_forward_backward_seconds": float(np.mean(durations)),
            "minimum_forward_backward_seconds": float(min(durations)),
            "synthetic_cross_entropy_losses": losses,
            **memory,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
        },
        "interpretation": (
            "Synthetic CPU forward/backward timing and process peak working set; "
            "not a training result or a dataset throughput estimate."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = _benchmark(args.config, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
