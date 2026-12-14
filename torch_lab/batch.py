"""PyCharm 直接运行。--check 只测试合成输入，结果写入临时目录。"""
import json
import random
import statistics as stats
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import torch
import torchvision

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import test_dataset, build_models, timing, write_csv

# 本轮只改变每批图片数量，线程数与组内基准一致。
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]
ROUNDS = 5
WARMUP = 4
REPEATS = 20


def experiment(out, check=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    rng = random.Random(42)
    # 重载校验完成后只需保留内存中的模型。
    with tempfile.TemporaryDirectory() as tmp:
        models = build_models(Path(tmp))
    if check:
        sizes, rounds, warm, reps = [1, 32, 128], 2, 1, 2
        x = torch.randn(128, 3, 32, 32)
    else:
        sizes, rounds, warm, reps = BATCH_SIZES, ROUNDS, WARMUP, REPEATS
        ds = test_dataset()
        x = torch.stack([ds[i][0] for i in range(max(32, max(sizes)))]).contiguous()
    config = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  engine=torch.backends.quantized.engine, threads=1, seed=42, sizes=sizes,
                  rounds=rounds, warmup_per_round=warm, repeats_per_round=reps, synthetic=check)
    (out / "environment.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    raw, records, anchors = [], [], []

    # 固定参考负载，帮助发现机器状态变化。不按参考值删除或修正数据。
    def reference():
        return stats.median(timing(models["torch_fp32"][0], x[:32], 1, 3)) / 1e6

    for r in range(1, rounds + 1):
        order = sizes.copy()
        rng.shuffle(order)
        print(f"第 {r}/{rounds} 轮，批量顺序 {order}", flush=True)
        for pos, b in enumerate(order):
            names = list(models)
            if (r + sizes.index(b)) % 2:
                names.reverse()
            before = reference()
            for name in names:
                times = timing(models[name][0], x[:b], warm, reps)
                key = dict(round=r, position=pos+1, batch=b, model=name)
                raw.extend(dict(**key, trial=i, ns=v) for i, v in enumerate(times, 1))
                # 实际吞吐量 = 总图片数 / 总计时秒数，包含慢样本。
                records.append(dict(**key, median_ms=stats.median(times)/1e6,
                                    images_s=b*reps*1e9/sum(times)))
            anchors.append(dict(round=r, batch=b, before_ms=before, after_ms=reference()))
        write_csv(out / "rounds.csv", records)
        write_csv(out / "raw.csv", raw)
        write_csv(out / "reference.csv", anchors)
    summary = []
    for name in models:
        print(f"\n{name}  |  各列取各轮中位数")
        print("每批张数    整批毫秒    摊到每张毫秒    每秒张数    各轮每秒张数范围")
        for b in sizes:
            subset = [a for a in records if a["model"] == name and a["batch"] == b]
            assert len(subset) == rounds
            ms = stats.median(a["median_ms"] for a in subset)
            rates = [a["images_s"] for a in subset]
            rate = stats.median(rates)
            summary.append(dict(model=name, batch=b, batch_ms=ms, amortized_ms=ms/b,
                                images_s=rate, min_images_s=min(rates), max_images_s=max(rates)))
            print(f"{b:6d} {ms:13.3f} {ms/b:14.3f} {rate:12.1f}     {min(rates):.1f} ~ {max(rates):.1f}")
    write_csv(out / "summary.csv", summary)
    refs = [a[k] for a in anchors for k in ("before_ms", "after_ms")]
    print(f"固定参考（FP32 每批32张）范围 {min(refs):.2f} ~ {max(refs):.2f} ms")
    assert len(raw) == len(sizes)*rounds*reps*len(models)


if __name__ == "__main__":
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            experiment(Path(tmp), True)
        print("CHECK OK")
    else:
        folder = HERE / "runs" / datetime.now().strftime("batch_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        experiment(folder)
        print("结果目录", folder)
