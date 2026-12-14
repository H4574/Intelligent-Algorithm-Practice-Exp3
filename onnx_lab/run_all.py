from __future__ import annotations

import json
import time
from pathlib import Path

from onnx_lab.consistency import check_fp32_consistency
from onnx_lab.evaluate_onnx import evaluate_models
from onnx_lab.export_onnx import export_fp32_onnx
from onnx_lab.paths import (
    ARTIFACTS_DIR,
    METRICS_CSV,
    RESULTS_DIR,
)
from onnx_lab.quantize_onnx import quantize_fp32_to_qdq


def main() -> None:
    started = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Exporting FP32 ONNX with dynamic batch...")
    exported = export_fp32_onnx()
    print(f"      {exported['bytes']} bytes")

    print("[2/5] Checking PyTorch and ORT FP32 consistency...")
    consistency = check_fp32_consistency()
    print(
        "      max_abs_error="
        f"{consistency['max_absolute_error']:.6g}, "
        f"top1_agreement={consistency['top1_agreement_pct']:.2f}%"
    )

    print("[3/5] Running MinMax calibration on 512 training images...")
    print("[4/5] Quantizing FP32 ONNX to static QDQ INT8...")
    quantized = quantize_fp32_to_qdq()
    print(
        f"      fp32={quantized['input_bytes']} bytes, "
        f"int8={quantized['output_bytes']} bytes"
    )

    print("[5/5] Evaluating on the full 10,000-image test set and timing CPU...")
    rows = evaluate_models()
    elapsed = time.perf_counter() - started
    summary = {
        "elapsed_seconds": elapsed,
        "metrics_csv": str(METRICS_CSV),
        "rows": rows,
    }
    (RESULTS_DIR / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
