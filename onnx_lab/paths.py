from __future__ import annotations

from pathlib import Path


LAB_DIR = Path(__file__).resolve().parent
ROOT = LAB_DIR.parent
ARTIFACTS_DIR = LAB_DIR / "artifacts"
RESULTS_DIR = LAB_DIR / "results"

FP32_MODEL = ARTIFACTS_DIR / "simplecnn_fp32.onnx"
INT8_QDQ_MODEL = ARTIFACTS_DIR / "simplecnn_int8_qdq.onnx"

CONSISTENCY_REPORT = RESULTS_DIR / "consistency_report.json"
CALIBRATION_REPORT = RESULTS_DIR / "calibration_report.json"
QUANTIZATION_REPORT = RESULTS_DIR / "quantization_report.json"
ENVIRONMENT_REPORT = RESULTS_DIR / "run_environment.json"
TIMING_RAW = RESULTS_DIR / "timing_raw.json"
METRICS_CSV = RESULTS_DIR / "metrics.csv"
