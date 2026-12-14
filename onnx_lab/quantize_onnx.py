from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from common import calibration_ids, dataset
from onnx_lab.paths import (
    CALIBRATION_REPORT,
    FP32_MODEL,
    INT8_QDQ_MODEL,
    QUANTIZATION_REPORT,
)


class CifarCalibrationReader(CalibrationDataReader):
    """Feed the 512 fixed calibration images in deterministic order."""

    def __init__(self, input_name: str) -> None:
        super().__init__()
        self.input_name = input_name
        self.dataset = dataset(train=True, download=False)
        self.indices = calibration_ids()
        self.position = 0
        self.images: list[np.ndarray] = []

        for index in self.indices:
            image, _ = self.dataset[index]
            as_numpy = image.detach().cpu().numpy().astype(np.float32)
            self.images.append(np.expand_dims(as_numpy, axis=0))

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.position >= len(self.images):
            return None
        batch = {self.input_name: self.images[self.position]}
        self.position += 1
        return batch

    def rewind(self) -> None:
        self.position = 0


def _write_calibration_report(reader: CifarCalibrationReader) -> dict:
    images = np.concatenate(reader.images, axis=0)
    report = {
        "count": int(images.shape[0]),
        "indices_count": len(reader.indices),
        "first_10_indices": reader.indices[:10],
        "last_10_indices": reader.indices[-10:],
        "source": "common.dataset(train=True), common.calibration_ids()",
        "seed": 42,
        "skipped_validation_count": 5000,
        "shape": list(images.shape),
        "dtype": str(images.dtype),
        "channel_min": images.min(axis=(0, 2, 3)).tolist(),
        "channel_max": images.max(axis=(0, 2, 3)).tolist(),
        "channel_mean": images.mean(axis=(0, 2, 3)).tolist(),
        "channel_std": images.std(axis=(0, 2, 3)).tolist(),
    }
    CALIBRATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def _node_summary(model: onnx.ModelProto) -> dict:
    initializers = {initializer.name for initializer in model.graph.initializer}
    dequantize_outputs = {
        node.output[0]
        for node in model.graph.node
        if node.op_type == "DequantizeLinear" and node.output
    }

    qdq_wrapped: list[dict] = []
    unconverted_compute_nodes: list[dict] = []
    compute_ops = {"Conv", "Gemm", "MatMul"}

    for index, node in enumerate(model.graph.node):
        node_name = node.name or f"{node.op_type}_{index}"
        wrapped = any(
            input_name in dequantize_outputs for input_name in node.input
        )
        if node.op_type in compute_ops and wrapped:
            qdq_wrapped.append(
                {"name": node_name, "op_type": node.op_type}
            )
        if node.op_type in compute_ops and not wrapped:
            unconverted_compute_nodes.append(
                {"name": node_name, "op_type": node.op_type}
            )

    quantized_weights = sorted(
        {
            node.input[0]
            for node in model.graph.node
            if node.op_type == "DequantizeLinear"
            and node.input
            and node.input[0] in initializers
        }
    )
    return {
        "operator_counts": dict(
            sorted(Counter(node.op_type for node in model.graph.node).items())
        ),
        "qdq_wrapped_compute_nodes": qdq_wrapped,
        "unconverted_compute_nodes": unconverted_compute_nodes,
        "quantized_weight_tensors": quantized_weights,
    }


def quantize_fp32_to_qdq(
    input_path: Path = FP32_MODEL,
    output_path: Path = INT8_QDQ_MODEL,
) -> dict:
    """Create a statically calibrated QDQ INT8 ONNX model."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"FP32 ONNX model not found: {input_path}. Run export first."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_model = onnx.load(str(input_path))
    input_name = fp32_model.graph.input[0].name
    reader = CifarCalibrationReader(input_name)
    calibration = _write_calibration_report(reader)

    quantize_static(
        model_input=str(input_path),
        model_output=str(output_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
        calibrate_method=CalibrationMethod.MinMax,
        use_external_data_format=False,
    )

    quantized_model = onnx.load(str(output_path))
    onnx.checker.check_model(quantized_model)
    report = {
        "input_model": str(input_path),
        "output_model": str(output_path),
        "input_bytes": input_path.stat().st_size,
        "output_bytes": output_path.stat().st_size,
        "size_ratio": output_path.stat().st_size / input_path.stat().st_size,
        "quant_format": "QDQ",
        "activation_type": "QInt8",
        "weight_type": "QInt8",
        "per_channel": True,
        "calibration_method": "MinMax",
        "calibration": calibration,
        "fp32_graph": _node_summary(fp32_model),
        "qdq_graph": _node_summary(quantized_model),
    }
    QUANTIZATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    QUANTIZATION_REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(quantize_fp32_to_qdq(), ensure_ascii=False, indent=2))
