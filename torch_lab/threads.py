"""直接运行进行线程数实验。--check 仅使用合成图片检查流程。"""
from datetime import datetime
from pathlib import Path
from statistics import median
import json
import platform
import random
import sys
import tempfile

import torch
import torchvision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import test_dataset, build_models, timing, write_csv, WARMUP, REPEATS

# 主要自变量。第一轮对照保留 1，后续可以在最快值附近增加测试点。
THREAD_COUNTS = [1, 3, 4, 5, 6, 7, 8, 12, 16]
ROUNDS = 5


def sweep(out, check=False):
    torch.manual_seed(42)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    # 重载校验完成后只需保留内存中的模型。
    with tempfile.TemporaryDirectory() as tmp:
        models = build_models(Path(tmp))
    if check:
        x = torch.rand(32, 3, 32, 32)
        counts, warmup, repeats, rounds = [1, 2], 1, 2, 2
    else:
        ds = test_dataset()
        x = torch.stack([ds[i][0] for i in range(32)]).contiguous()
        counts, warmup, repeats, rounds = THREAD_COUNTS, WARMUP, REPEATS, ROUNDS
    config = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  cpu=platform.processor(), backend=torch.backends.quantized.engine,
                  threads=counts, rounds=rounds, warmup=warmup, repeats=repeats,
                  seed=42, interop=1, synthetic=check)
    (out / "environment.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rng = random.Random(42)
    raw, records = [], []
    for r in range(1, rounds + 1):
        # 改变测试先后顺序，减轻温度、后台负载等随时间变化的影响。
        order = counts.copy()
        rng.shuffle(order)
        for k in order:
            torch.set_num_threads(k)
            assert torch.get_num_threads() == k
            print(f"第 {r}/{rounds} 轮  |  正在测试 {k} 线程", flush=True)
            cases = [(name, b) for name in models for b in (1, 32)]
            rng.shuffle(cases)
            for name, b in cases:
                times = timing(models[name][0], x[:b], warmup, repeats)
                key = dict(round=r, threads=k, model=name, batch=b)
                raw.extend(dict(**key, trial=i, ns=v) for i, v in enumerate(times, 1))
                records.append(dict(**key, ms=median(times)/1e6))
        write_csv(out / "raw.csv", raw)
        write_csv(out / "rounds.csv", records)

    summary = []
    print("\n各配置耗时（毫秒，越小越快，32 张按整批计）")
    print("线程数    原始单张    量化单张    原始32张    量化32张")
    for k in sorted(counts):
        row = {"threads": k}
        for b in (1, 32):
            for name in models:
                values = [v["ms"] for v in records if v["threads"] == k
                          and v["batch"] == b and v["model"] == name]
                assert len(values) == rounds
                row[f"{name}_b{b}_ms"] = median(values)
        summary.append(row)
        print(f"{k:5d}" + "".join(f"{v:12.4f}" for v in list(row.values())[1:]))
    write_csv(out / "summary.csv", summary)
    print("\n本次各列最低耗时（相对同模型、同批量的 1 线程）")
    for key, title in zip(list(summary[0])[1:], ["原始单张", "量化单张", "原始32张", "量化32张"]):
        best = min(summary, key=lambda row: row[key])
        print(f"{title}   {best['threads']} 线程   {best[key]:.4f} ms   加速比 {summary[0][key]/best[key]:.2f} 倍")
    assert len(raw) == len(counts) * rounds * repeats * 4


if __name__ == "__main__":
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            sweep(Path(tmp), True)
        print("CHECK OK - synthetic only")
    else:
        if 1 not in THREAD_COUNTS or len(set(THREAD_COUNTS)) != len(THREAD_COUNTS) or min(THREAD_COUNTS) < 1:
            raise ValueError("请保留 1 线程对照，线程数应为不重复的正整数")
        folder = HERE / "runs" / datetime.now().strftime("threads_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        sweep(folder)
        print("结果目录", folder)
