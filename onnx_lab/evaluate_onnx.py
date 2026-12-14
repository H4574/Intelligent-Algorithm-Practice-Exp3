from __future__ import annotations

import csv
import ctypes
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision

from common import dataset
from onnx_lab.consistency import make_session
from onnx_lab.paths import (
    ENVIRONMENT_REPORT,
    FP32_MODEL,
    INT8_QDQ_MODEL,
    METRICS_CSV,
    TIMING_RAW,
)


CSV_FIELDS = (
    "model",
    "bytes",
    "correct",
    "total",
    "top1_pct",
    "b1_ms",
    "b32_ms",
    "b32_ms_per_image",
)


def _total_memory_gb() -> float | None:
    if sys.platform != "win32":
        return None

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return status.ullTotalPhys / 1024**3
    return None


def write_environment_report() -> dict:
    report = {
        "operating_system": platform.platform(),
        "cpu": platform.processor() or "not reported",
        "cpu_count": os.cpu_count(),
        "memory_gb": _total_memory_gb(),
        "gpu": "未使用（纯 CPU 推理）",
        "gpu_memory_gb": "未使用（纯 CPU 推理）",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "threads": {
            "pytorch": 1,
            "onnxruntime_intra_op": 1,
            "onnxruntime_inter_op": 1,
        },
    }
    ENVIRONMENT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    ENVIRONMENT_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def _batched_tensors(dataset_obj, start: int, count: int) -> np.ndarray:
    tensors = [
        dataset_obj[index][0].detach().cpu()
        for index in range(start, start + count)
    ]
    return torch.stack(tensors).numpy().astype(np.float32)


def _benchmark_batch(
    session: ort.InferenceSession,
    input_name: str,
    output_name: str,
    input_batch: np.ndarray,
    warmup: int = 20,
    repeats: int = 100,
) -> dict:
    for _ in range(warmup):
        session.run([output_name], {input_name: input_batch})

    timings_ns: list[int] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        session.run([output_name], {input_name: input_batch})
        timings_ns.append(time.perf_counter_ns() - started)

    return {
        "warmup": warmup,
        "repeats": repeats,
        "timings_ns": timings_ns,
        "median_ms": statistics.median(timings_ns) / 1_000_000,
        "mean_ms": statistics.fmean(timings_ns) / 1_000_000,
        "min_ms": min(timings_ns) / 1_000_000,
        "max_ms": max(timings_ns) / 1_000_000,
    }


def _evaluate_accuracy(
    session: ort.InferenceSession,
    input_name: str,
    output_name: str,
    dataset_obj,
    batch_size: int = 256,
) -> tuple[int, int]:
    correct = 0
    total = len(dataset_obj)
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        tensors = [
            dataset_obj[index][0].detach().cpu()
            for index in range(start, stop)
        ]
        labels = [
            int(dataset_obj[index][1])
            for index in range(start, stop)
        ]
        inputs = torch.stack(tensors).numpy().astype(np.float32)
        logits = session.run([output_name], {input_name: inputs})[0]
        predictions = logits.argmax(axis=1)
        correct += int((predictions == np.asarray(labels)).sum())
    return correct, total


def _evaluate_one(
    model_key: str,
    model_path: Path,
    dataset_obj,
    first_32: np.ndarray,
) -> tuple[dict, dict]:
    session = make_session(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    correct, total = _evaluate_accuracy(
        session,
        input_name,
        output_name,
        dataset_obj,
    )
    batch1 = _benchmark_batch(
        session,
        input_name,
        output_name,
        first_32[:1],
    )
    batch32 = _benchmark_batch(
        session,
        input_name,
        output_name,
        first_32[:32],
    )

    row = {
        "model": model_key,
        "bytes": model_path.stat().st_size,
        "correct": correct,
        "total": total,
        "top1_pct": 100.0 * correct / total,
        "b1_ms": batch1["median_ms"],
        "b32_ms": batch32["median_ms"],
        "b32_ms_per_image": batch32["median_ms"] / 32,
    }
    raw = {
        "model_path": str(model_path),
        "batch1": batch1,
        "batch32": batch32,
    }
    return row, raw


def evaluate_models() -> list[dict]:
    torch.set_num_threads(1)
    test_dataset = dataset(train=False, download=False)
    first_32 = _batched_tensors(test_dataset, 0, 32)
    environment = write_environment_report()

    rows: list[dict] = []
    raw: dict[str, dict] = {}
    for key, path in (
        ("ort_fp32", FP32_MODEL),
        ("ort_int8", INT8_QDQ_MODEL),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing ONNX model: {path}")
        row, model_raw = _evaluate_one(
            key,
            path,
            test_dataset,
            first_32,
        )
        rows.append(row)
        raw[key] = model_raw

    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    raw_payload = {
        "environment": environment,
        "protocol": {
            "dataset": "CIFAR-10 test, fixed order, no augmentation, no drop_last",
            "input_prefix": 32,
            "batches": [1, 32],
            "warmup": 20,
            "measured_runs": 100,
            "timer": "time.perf_counter_ns",
            "reported": "median milliseconds",
        },
        "models": raw,
    }
    TIMING_RAW.write_text(
        json.dumps(raw_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate_models(), ensure_ascii=False, indent=2))
