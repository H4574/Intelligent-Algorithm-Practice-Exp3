"""Windows 下通过 python prepare.py A/B/C 安装和自检。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

os.chdir(Path(__file__).resolve().parent)
parser = argparse.ArgumentParser()
parser.add_argument("role", choices=["A", "B", "C", "ALL"], type=str.upper)
parser.add_argument("--check", action="store_true")
parser.add_argument("--data", action="store_true")
args = parser.parse_args()
if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
    sys.exit("请使用 Python 3.12 x64")

if not args.check and not args.data:
    env_dir = Path(".venv-all" if args.role == "ALL" else ".venv")
    exe = env_dir / "Scripts/python.exe"
    if not exe.exists():
        subprocess.check_call([sys.executable, "-m", "venv", str(env_dir)])
    pip = [str(exe), "-m", "pip"]
    pins = Path("requirements.txt").read_text(encoding="utf-8-sig").splitlines()
    torch_pins = [line for line in pins if line.startswith(("torch==", "torchvision=="))]
    subprocess.check_call(pip + ["install", *torch_pins,
                                 "--index-url", "https://download.pytorch.org/whl/cpu"])
    extra = []
    if args.role in ("B", "ALL"):
        extra.extend(["onnx==1.18.0", "onnxruntime==1.22.1"])
    if args.role in ("C", "ALL"):
        extra.extend(["gradio==6.33.0", "socksio==1.0.0"])
    subprocess.check_call(pip + ["install", "-r", "requirements.txt"] + extra)
    subprocess.check_call(pip + ["check"])
    subprocess.check_call([str(exe), __file__, args.role, "--check"])
    sys.exit()

import torch
import torchvision
from PIL import Image
from common import load_model, preprocess, dataset, calibration_ids

print(sys.executable, torch.__version__, torchvision.__version__)
with torch.inference_mode():
    model = load_model()
    x = preprocess(Image.new("RGB", (40, 35))).unsqueeze(0)
    y = model(x)
    assert y.shape == (1, 10) and torch.isfinite(y).all()
if args.role in ("A", "ALL"):
    from torch.ao.quantization import quantize_dynamic
    assert set(torch.backends.quantized.supported_engines) & {"x86", "fbgemm", "onednn"}
if args.role in ("B", "ALL"):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_static
    assert "CPUExecutionProvider" in ort.get_available_providers()
    print(onnx.__version__, ort.__version__)
if args.role in ("C", "ALL"):
    import gradio as gr
    print(gr.__version__, gr.Interface)
if args.data:
    ds = dataset(download=True)
    assert len(ds) == 10000
    if args.role in ("B", "ALL"):
        assert len(dataset(train=True)) == 50000 and len(set(calibration_ids())) == 512
    print("DATA OK")
print("READY", args.role, "CPU [1, 10]")
