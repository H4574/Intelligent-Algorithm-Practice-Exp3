from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from common import dataset, load_model
from onnx_lab.paths import CONSISTENCY_REPORT, FP32_MODEL


def make_session(model_path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def check_fp32_consistency(
    model_path: Path = FP32_MODEL,
    sample_count: int = 32,
) -> dict:
    """Compare PyTorch logits and ORT FP32 logits on the same test inputs."""
    torch.set_num_threads(1)
    test_dataset = dataset(train=False, download=False)
    tensors = [
        test_dataset[index][0].detach().cpu()
        for index in range(sample_count)
    ]
    batch_tensor = torch.stack(tensors).to(torch.float32)
    batch_numpy = batch_tensor.numpy()

    model = load_model()
    with torch.inference_mode():
        torch_logits = model(batch_tensor).cpu().numpy()

    session = make_session(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ort_logits = session.run(
        [output_name],
        {input_name: batch_numpy},
    )[0]

    torch_predictions = torch_logits.argmax(axis=1)
    ort_predictions = ort_logits.argmax(axis=1)
    absolute_error = np.abs(torch_logits - ort_logits)
    report = {
        "model": str(model_path),
        "samples": sample_count,
        "input_shape": list(batch_numpy.shape),
        "torch_output_shape": list(torch_logits.shape),
        "ort_output_shape": list(ort_logits.shape),
        "max_absolute_error": float(absolute_error.max()),
        "mean_absolute_error": float(absolute_error.mean()),
        "top1_agreement": float(
            (torch_predictions == ort_predictions).mean()
        ),
        "top1_agreement_pct": float(
            100.0 * (torch_predictions == ort_predictions).mean()
        ),
    }
    CONSISTENCY_REPORT.parent.mkdir(parents=True, exist_ok=True)
    CONSISTENCY_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            check_fp32_consistency(),
            ensure_ascii=False,
            indent=2,
        )
    )
