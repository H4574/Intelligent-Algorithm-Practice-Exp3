# Role B · ONNX 导出、静态量化与 CPU 评估

本目录负责实验三方向四中的 ONNX FP32 与 QDQ 静态 INT8 两条路线。

## 运行前

在仓库根目录完成角色 B 的环境与数据准备：

```powershell
python prepare.py B
.\.venv\Scripts\python.exe prepare.py B --data
```

## 一键运行

```powershell
.\.venv\Scripts\python.exe -m onnx_lab.run_all
```

脚本依次执行：

1. 使用 `torch.onnx.export`、`opset=17`、`dynamo=False` 导出动态批量 FP32 ONNX。
2. 在前 32 张测试图上比较 PyTorch 与 ORT FP32 输出。
3. 用 `calibration_ids()` 返回的 512 张训练图片做 MinMax 校准。
4. 生成 QDQ 静态 INT8 ONNX。
5. 在完整 10000 张测试集上评估，按单线程 CPU 协议测量单张与 32 张延迟。

## 结果文件

```text
artifacts/simplecnn_fp32.onnx
artifacts/simplecnn_int8_qdq.onnx
results/metrics.csv
results/consistency_report.json
results/calibration_report.json
results/quantization_report.json
results/timing_raw.json
results/run_environment.json
results/run_summary.json
```

`metrics.csv` 包含角色 B 的两行结果：`ort_fp32`、`ort_int8`。角色 A 的 `torch_fp32`、`torch_dynamic` 由角色 A 提交，最终由组长合并同机复测数据。

## 单独运行各阶段

```powershell
.\.venv\Scripts\python.exe -m onnx_lab.export_onnx
.\.venv\Scripts\python.exe -m onnx_lab.consistency
.\.venv\Scripts\python.exe -m onnx_lab.quantize_onnx
.\.venv\Scripts\python.exe -m onnx_lab.evaluate_onnx
```
