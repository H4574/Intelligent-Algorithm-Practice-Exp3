from __future__ import annotations

import json
from pathlib import Path

import onnx
import torch

from common import load_model
from onnx_lab.paths import ARTIFACTS_DIR, FP32_MODEL, RESULTS_DIR


def export_fp32_onnx(
    output_path: Path = FP32_MODEL,
    opset_version: int = 17,
) -> dict:
    """Export the public SimpleCNN with a dynamic batch dimension."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = load_model()
    dummy_input = torch.randn(1, 3, 32, 32, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={
            "images": {0: "batch"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    summary = {
        "artifact": str(output_path),
        "bytes": output_path.stat().st_size,
        "opset_version": opset_version,
        "input_names": ["images"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "images": {"0": "batch"},
            "logits": {"0": "batch"},
        },
        "dummy_input_shape": list(dummy_input.shape),
        "onnx_version": onnx.__version__,
        "torch_version": torch.__version__,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "export_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(json.dumps(export_fp32_onnx(), ensure_ascii=False, indent=2))
