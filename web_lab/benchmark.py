"""C.组员二：网页演示链路的本地延迟记录（不替代 A/B 的正式指标）。"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import gradio
import torch
import torchvision
from PIL import Image

from common import load_model

from .app import predict

EXAMPLES = Path(__file__).resolve().parent / "examples"
RESULTS = Path(__file__).resolve().parent / "results"
IMAGE = EXAMPLES / "correct_horse.png"


def measure_predict(image, count=200, warmup=20):
    for _ in range(warmup):
        predict(image)
    values = []
    for _ in range(count):
        start = time.perf_counter_ns()
        predict(image)
        values.append((time.perf_counter_ns() - start) / 1_000_000)
    values.sort()
    return {
        "count": count,
        "median_ms": values[count // 2],
        "p95_ms": values[int(count * 0.95)],
        "mean_ms": sum(values) / count,
        "min_ms": values[0],
        "max_ms": values[-1],
    }


def main():
    image = Image.open(IMAGE).convert("RGB")
    load_times = []
    for _ in range(10):
        start = time.perf_counter_ns()
        load_model()
        load_times.append((time.perf_counter_ns() - start) / 1_000_000)
    load_times.sort()

    default_threads = torch.get_num_threads()
    default_result = measure_predict(image)
    torch.set_num_threads(1)
    single_thread_result = measure_predict(image)
    torch.set_num_threads(default_threads)

    results = {
        "note": (
            "仅用于网页演示链路的本地调试；A/B 的正式指标由组长按 README "
            "的单线程协议复测，本文件不写入 metrics.csv。"
        ),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "gradio": gradio.__version__,
        "cuda_available": torch.cuda.is_available(),
        "default_torch_threads": default_threads,
        "model_load": {
            "count": len(load_times),
            "median_ms": load_times[len(load_times) // 2],
            "min_ms": load_times[0],
            "max_ms": load_times[-1],
        },
        "predict_default_threads": default_result,
        "predict_single_thread": single_thread_result,
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "web_benchmark.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
