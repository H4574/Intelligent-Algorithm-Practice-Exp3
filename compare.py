"""Same-machine CPU comparison. Run with python -s compare.py."""
from datetime import datetime
from importlib.metadata import version
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    # PyCharm 可能沿用课程项目的 Conda 解释器，在导入依赖前切换。
    script = Path(__file__).resolve()
    env_dir = script.parent / ".venv-all"
    python = env_dir / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.prefix).resolve() != env_dir.resolve():
        if Path(sys.executable) == python:
            sys.exit("复测环境未正确激活，请检查 .venv-all/pyvenv.cfg")
        print("已切换到实验三复测环境", python, flush=True)
        sys.exit(subprocess.call([str(python), "-s", str(script), *sys.argv[1:]]))
    print("当前解释器", sys.executable, flush=True)

import torch
import torchvision
import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image

from common import ROOT, LABELS
from torch_lab.run import build_models, test_dataset, timing, write_csv
from onnx_lab.consistency import make_session
from onnx_lab.paths import FP32_MODEL, INT8_QDQ_MODEL


def runner(path):
    session = make_session(path)
    key = session.get_inputs()[0].name
    return lambda x: session.run(None, {key: x})[0]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    ds = test_dataset()
    if len(ds) != 10000:
        raise ValueError("需要完整的 CIFAR-10 测试集")
    gradio_version, onnx_version = version("gradio"), version("onnx")
    out = ROOT / "comparison" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("本次结果目录", out)
    with torch.inference_mode(False), tempfile.TemporaryDirectory() as folder:
        models = build_models(Path(folder))
    for name, path in (("ort_fp32", FP32_MODEL), ("ort_int8", INT8_QDQ_MODEL)):
        models[name] = runner(path), path.stat().st_size
    env = dict(python=platform.python_version(), os=platform.platform(), cpu=platform.processor(),
               torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
               pillow=PIL.__version__, onnxruntime=ort.__version__, threads=1, device="CPU",
               engine=torch.backends.quantized.engine, warmup=20, repeats=100, eval_batch=32)
    env.update(gradio=gradio_version, onnx=onnx_version)
    print(f"CPU 单线程 | PyTorch {env['torch']} | ONNX Runtime {env['onnxruntime']}")
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf8")
    batch = torch.stack([ds[i][0] for i in range(32)])
    raw, metrics = [], {}
    for name, (model, size) in models.items():
        row = metrics[name] = dict(model=name, bytes=size, correct=0, total=0, top1_pct=0)
        for b in (1, 32):
            x = batch[:b].contiguous()
            times = timing(model, x.numpy() if name.startswith("ort") else x, 20, 100)
            raw.extend(dict(model=name, batch=b, trial=i, ns=t) for i, t in enumerate(times, 1))
            row[f"b{b}_ms"] = statistics.median(times) / 1e6
        row["b32_ms_per_image"] = row["b32_ms"] / 32
        print(f"{name:14} 单张 {row['b1_ms']:.4f} ms | 32 张整批 {row['b32_ms']:.4f} ms")
    write_csv(out / "timing.csv", raw)

    labels, preds = [], {name: [] for name in models}
    max_error = 0
    for x, y in torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False):
        labels.extend(y.tolist())
        logits = {}
        for name, (model, _) in models.items():
            z = model(x.numpy()) if name.startswith("ort") else model(x).numpy()
            if z.shape != (len(y), 10) or not np.isfinite(z).all():
                raise ValueError(name)
            logits[name] = z
            preds[name].extend(z.argmax(1).tolist())
        max_error = max(max_error, float(abs(logits["torch_fp32"] - logits["ort_fp32"]).max()))
        if len(labels) % 2000 == 0:
            print(len(labels), "/ 10000")
    y = np.array(labels)
    if len(y) != 10000 or not np.all(np.bincount(y) == 1000):
        raise ValueError("测试集类别数量异常")
    base = np.array(preds["torch_fp32"])
    classes, changes = [], []
    for name, values in preds.items():
        p = np.array(values)
        ok = p == y
        metrics[name].update(correct=int(ok.sum()), total=len(y), top1_pct=round(float(ok.mean())*100, 2))
        changes.append(dict(model=name, changed=(p != base).sum(), lost=((base == y) & ~ok).sum(),
                            gained=((base != y) & ok).sum()))
        for i, label in enumerate(LABELS):
            wrong = np.bincount(p[(y == i) & ~ok], minlength=10)
            classes.append(dict(model=name, label=label, recall_pct=round(ok[y == i].mean()*100, 2),
                                confused_with=LABELS[wrong.argmax()], errors=wrong.max()))
        print(f"{name:14} {ok.sum()}/{len(y)} | 准确率 {metrics[name]['top1_pct']:.2f}%"
              f" | {metrics[name]['bytes']:,} 字节 | 相对原模型改变 {changes[-1]['changed']} 张")
    print("两种 FP32 输出最大绝对误差", max_error)
    write_csv(out / "metrics.csv", list(metrics.values()))
    write_csv(out / "classes.csv", classes)
    write_csv(out / "changes.csv", changes)
    write_csv(out / "predictions.csv", [dict(index=i, label=v, **{k: p[i] for k,p in preds.items()})
                                         for i,v in enumerate(labels)])
    (out / "consistency.json").write_text(json.dumps(dict(fp32_max_abs=max_error)), encoding="utf8")
    print("两个 INT8 模型预测不同的张数", sum(a != b for a, b in zip(preds["torch_dynamic"], preds["ort_int8"])))
    check_web(out)


def check_web(out):
    from web_lab.check_examples import CASES, EXAMPLES, predict
    examples = []
    for file, label, expected in CASES:
        with Image.open(EXAMPLES / file) as image:
            scores = predict(image)
        actual = max(scores, key=scores.get)
        if len(scores) != 10 or abs(sum(scores.values()) - 1) > 1e-4 or actual != expected:
            raise ValueError(file)
        examples.append(dict(file=file, label=label, predicted=actual, confidence=scores[actual]))
    if predict(None) != {}:
        raise ValueError("空输入异常")
    write_csv(out / "web.csv", examples)
    print("网页预测函数检查通过，6 张样例和空输入均符合预期")


if __name__ == "__main__":
    main()
