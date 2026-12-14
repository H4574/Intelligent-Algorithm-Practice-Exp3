"""在 PyCharm 直接运行。默认跑单线程对照，--check 只做合成输入自检。"""
import argparse
import csv
import json
import platform
import statistics
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter, perf_counter_ns

import torch
import torchvision
from torch import nn
from torch.ao.quantization import quantize_dynamic
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import load_model, preprocess, SimpleCNN

# 第一轮保持 1。后续只修改这个值，观察线程调度开销与并行计算的影响。
THREADS = 1
WARMUP = 20
REPEATS = 100
EVAL_BATCH = 32


def test_dataset():
    """兼容独立仓库和本地课程目录，优先使用仓库内的数据。"""
    for data in (ROOT / "data", ROOT.parent / "data"):
        if (data / "cifar-10-batches-py").is_dir():
            return torchvision.datasets.CIFAR10(
                str(data), train=False, transform=preprocess, download=False)
    raise FileNotFoundError("请在实验三根目录执行 python prepare.py A --data")


def build_models(folder):
    fp = load_model()
    start = perf_counter()
    # 在副本上转换，原模型保持不变。只对两个全连接层使用动态量化。
    quant = quantize_dynamic(fp, {nn.Linear}, dtype=torch.qint8, inplace=False)
    print(f"转换耗时 {(perf_counter()-start)*1000:.2f} ms（不计入推理）")
    layers = [name for name, layer in quant.named_modules() if isinstance(layer, DynamicLinear)]
    if layers != ["fc1", "fc2"] or any(getattr(quant, k).weight().dtype != torch.qint8 for k in layers):
        raise RuntimeError(f"量化层异常 {layers}")
    if any(getattr(quant, f"conv{i}").weight.dtype != torch.float32 for i in range(1, 4)):
        raise RuntimeError("卷积层精度异常")
    dense = sum(getattr(fp, k).weight.numel() for k in layers)
    total = sum(p.numel() for p in fp.parameters())
    print(f"INT8 权重 {layers} 共 {dense:,} / {total:,} 个参数，卷积保留 FP32")
    result = {}
    for name, model in [("torch_fp32", fp), ("torch_dynamic", quant)]:
        # 使用相同的归档文件名，避免文件名长度影响字节数。
        path = folder / name / "model.pt"
        path.parent.mkdir()
        torch.save(model.state_dict(), path)
        restored = SimpleCNN().eval()
        if name == "torch_dynamic":
            restored = quantize_dynamic(restored, {nn.Linear}, dtype=torch.qint8)
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        with torch.inference_mode():
            x = torch.randn(2, 3, 32, 32)
            torch.testing.assert_close(restored(x), model(x))
        result[name] = (restored.eval(), path.stat().st_size)
    return result


@torch.inference_mode()
def timing(model, x, warmup, repeats):
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        model(x)
        times.append(perf_counter_ns() - start)
    return times


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(models, ds, out):
    counts = dict.fromkeys(models, 0)
    changes = []
    loader = torch.utils.data.DataLoader(ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=0)
    seen = 0
    for x, labels in loader:
        p, q = [models[key][0](x).argmax(1) for key in ("torch_fp32", "torch_dynamic")]
        for name, pred in zip(("torch_fp32", "torch_dynamic"), (p, q)):
            counts[name] += (pred == labels).sum().item()
        for j in (p != q).nonzero().flatten().tolist():
            changes.append(dict(index=seen+j, label=int(labels[j]), fp32=int(p[j]), dynamic=int(q[j])))
        seen += len(labels)
        if seen % 2000 == 0:
            print(f"已评估 {seen}/{len(ds)}", flush=True)
    if seen != len(ds):
        raise RuntimeError("测试集不完整")
    if changes:
        write_csv(out / "changes.csv", changes)
    lost = sum(r["label"] == r["fp32"] for r in changes)
    gained = sum(r["label"] == r["dynamic"] for r in changes)
    print(f"预测变化 {len(changes)} 张，其中由对变错 {lost} 张，由错变对 {gained} 张")
    return counts


def run(out, args):
    start = perf_counter()
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    env = dict(python=platform.python_version(), torch=str(torch.__version__),
               torchvision=str(torchvision.__version__), os=platform.platform(),
               cpu=platform.processor(), backend=torch.backends.quantized.engine,
               threads=torch.get_num_threads(), interop=1, device="cpu", cuda_used=False,
               warmup=WARMUP, repeats=REPEATS, eval_batch=EVAL_BATCH, timing_only=args.timing_only)
    print(f"PyTorch {torch.__version__} | CPU | {args.threads} 线程 | {env['backend']}", flush=True)
    models = build_models(out)
    if args.check:
        for m, _ in models.values():
            for n in (1, 32):
                x = torch.zeros(n, 3, 32, 32)
                assert len(timing(m, x, 1, 2)) == 2
        dummy = torch.utils.data.TensorDataset(torch.rand(35, 3, 32, 32), torch.arange(35) % 10)
        evaluate(models, dummy, out)
        print("CHECK OK（仅合成数据，临时文件自动清理）")
        return
    ds = test_dataset()
    if len(ds) != 10000:
        raise RuntimeError("需要完整的 CIFAR-10 测试集")
    x = torch.stack([ds[i][0] for i in range(32)]).contiguous()
    raw, rows = [], []
    for name, (model, size) in models.items():
        med = {}
        for n in (1, 32):
            times = timing(model, x[:n], WARMUP, REPEATS)
            raw.extend(dict(model=name, batch=n, trial=i, ns=v) for i, v in enumerate(times, 1))
            med[n] = statistics.median(times) / 1e6
        rows.append(dict(model=name, bytes=size, correct=None, total=None, top1_pct=None,
                         b1_ms=med[1], b32_ms=med[32], b32_ms_per_image=med[32]/32))
        print(f"{name} | {size:,} bytes | 单张 {med[1]:.4f} ms | 32 张整批 {med[32]:.4f} ms", flush=True)
    write_csv(out / "raw.csv", raw)
    env["setup_and_timing_s"] = perf_counter() - start
    if not args.timing_only:
        counts = evaluate(models, ds, out)
        for row in rows:
            k = counts[row["model"]]
            row.update(correct=k, total=len(ds), top1_pct=round(k * 100 / len(ds), 4))
            print(f"{row['model']} | {k}/{len(ds)} | {row['top1_pct']:.2f}%")
        if counts["torch_fp32"] != 8260:
            print("注意：FP32 与实验二 8260 张正确的记录有差异，请先核对。")
    write_csv(out / ("timing.csv" if args.timing_only else "metrics.csv"), rows)
    env["elapsed_s"] = perf_counter() - start
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print("结果目录", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("线程数必须大于零")
    if args.check:
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp), args)
    else:
        folder = HERE / "runs" / datetime.now().strftime(f"%Y%m%d_%H%M%S_%f_t{args.threads}")
        folder.mkdir(parents=True)
        run(folder, args)
